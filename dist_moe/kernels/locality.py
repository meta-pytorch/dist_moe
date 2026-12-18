"""Locality-domain (die) aware work distribution for the fused distributed kernels.

Experimental. On a GPU with two locality domains (dies), a single persistent
launch can keep each die working on the experts whose weights and activations
live in that die's memory: every work counter is split into one counter per
die, a CTA takes items from its own die's range first and then takes the other
die's remaining items. Enable it around a launch with
``with ld_split_groups(g):`` where experts ``[0, g)`` belong to die 0 and
``[g, G)`` to die 1.

``row_stage_store_cop`` selects the cache operator for the row-quantized
staging stores of the dispatch kernels (``"cs"`` evict-first is the default;
``None`` uses the default write-back policy so the staged tile can stay in L2
for the GEMM's TMA reads).
"""

import contextlib
import threading

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_STATE = threading.local()


def get_ld_split_group() -> int:
    """Return the active die split (number of experts on die 0), or 0 when off."""
    return getattr(_STATE, "split_group", 0)


def get_row_stage_store_cop():
    """Return the cache operator for row-quantized staging stores."""
    return getattr(_STATE, "row_cop", "cs")


def get_ld_middle_split() -> bool:
    """Whether the split group is chosen per call at the middle row (see below)."""
    return getattr(_STATE, "middle_split", False)


def get_ld_sm_mask() -> tuple:
    """Return the SM -> die mask (8 x 32-bit words; bit s set = SM s is on die 1)."""
    return getattr(_STATE, "sm_mask", ())


@contextlib.contextmanager
def ld_split_groups(
    split_group: int = 0,
    *,
    row_stage_store_cop="cs",
    sm_ld_mask=(),
    middle_split: bool = False,
):
    """Enable die-aware scheduling (``split_group > 0``) and/or a staging store policy.

    ``sm_ld_mask`` maps SM ids to dies for this GPU (measured by the caller,
    e.g. by running a kernel on a green context of each locality domain); it
    is compiled into the kernel, so each device gets its own build.
    """
    prev = (
        get_ld_split_group(),
        get_row_stage_store_cop(),
        get_ld_sm_mask(),
        get_ld_middle_split(),
    )
    if split_group and len(sm_ld_mask) != 8:
        raise ValueError("die-aware scheduling needs an 8-word SM -> die mask")
    _STATE.split_group = int(split_group)
    _STATE.row_cop = row_stage_store_cop
    _STATE.sm_mask = tuple(int(w) & 0xFFFFFFFF for w in sm_ld_mask)
    _STATE.middle_split = bool(middle_split and split_group)
    try:
        yield
    finally:
        (
            _STATE.split_group,
            _STATE.row_cop,
            _STATE.sm_mask,
            _STATE.middle_split,
        ) = prev


@dsl_user_op
def _smid(*, loc=None, ip=None) -> Int32:
    """Id of the SM executing this thread (%smid)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %smid;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def sm_die(MASK: cutlass.Constexpr):
    """Die (0/1) of the executing SM, from the compile-time SM -> die mask.

    The PTX register %locality_domain_id needs a newer toolchain than this
    DSL build, so the die comes from %smid and a per-device mask.
    """
    s = _smid()
    w = s >> Int32(5)
    word = cutlass.Uint32(MASK[0])
    for i in cutlass.range_constexpr(1, 8):
        if w == Int32(i):
            word = cutlass.Uint32(MASK[i])
    return Int32((word >> cutlass.Uint32(s & Int32(31))) & cutlass.Uint32(1))


@cute.jit
def ld_preferred_fetch(
    counter_ptr: cute.Pointer,
    die: Int32,
    split: Int32,
    total: Int32,
    dtype: cutlass.Constexpr = Int32,
):
    """Fetch one work index from ``[0, total)``, preferring this die's range.

    ``counter_ptr[0]`` hands out ``[0, split)`` (die 0's items) and
    ``counter_ptr[1]`` hands out ``[split, total)`` (die 1's items). A caller
    first draws from its own die's counter; once that range is exhausted it
    draws from the other counter. Every index is handed out exactly once;
    ``total`` is returned when both ranges are exhausted.
    """
    own_n = split
    own_base = Int32(0)
    oth_base = split
    if die != Int32(0):
        own_n = total - split
        own_base = split
        oth_base = Int32(0)
    oth_n = total - own_n
    idx = total
    own = Int32(
        cute.arch.atomic_add(counter_ptr + die, dtype(1), sem="relaxed", scope="gpu")
    )
    if own < own_n:
        idx = own_base + own
    else:
        oth = Int32(
            cute.arch.atomic_add(
                counter_ptr + (Int32(1) - die), dtype(1), sem="relaxed", scope="gpu"
            )
        )
        if oth < oth_n:
            idx = oth_base + oth
    return idx


def middle_split_group(sizes) -> int:
    """Host reference for ``ld_split_group``'s middle split (tests, planner parity).

    Returns the expert boundary ``g`` in ``[1, G)`` whose row prefix
    ``sum(sizes[:g])`` is closest to half of all rows; ties pick the lower ``g``.
    """
    total = sum(int(n) for n in sizes)
    best, best_distance, prefix = 1, None, 0
    for g in range(1, len(sizes)):
        prefix += int(sizes[g - 1])
        distance = abs(2 * prefix - total)
        if best_distance is None or distance < best_distance:
            best, best_distance = g, distance
    return best


@cute.jit
def ld_split_group(
    split_sizes: cute.Tensor,
    G: cutlass.Constexpr[int],
    SPLIT_GROUP: cutlass.Constexpr[int],
    MIDDLE: cutlass.Constexpr[bool],
):
    """Number of experts whose work prefers die 0 in this call.

    With ``MIDDLE`` the split is the expert boundary closest to the middle of
    this call's (padded) rows, the same rule the activation planner uses to
    place row operands, so work and memory split at the same row R0. Otherwise
    it is the fixed ``SPLIT_GROUP``.
    """
    split = Int32(SPLIT_GROUP)
    if cutlass.const_expr(MIDDLE):
        total = Int32(0)
        for g in cutlass.range(G, unroll=1):
            total += Int32(split_sizes[g])
        prefix = Int32(0)
        best_distance = Int32(0x7FFFFFFF)
        for g in cutlass.range(G - 1, unroll=1):
            prefix += Int32(split_sizes[g])
            distance = Int32(2) * prefix - total
            if distance < Int32(0):
                distance = Int32(0) - distance
            if distance < best_distance:
                best_distance = distance
                split = g + Int32(1)
    return split


@cute.jit
def ld_tile_split(
    split_sizes: cute.Tensor,
    M: Int32,
    N: Int32,
    K: Int32,
    G: cutlass.Constexpr[int],
    SPLIT_GROUP: cutlass.Constexpr[int],
    problem_type: cutlass.Constexpr[int],
    BLOCK_SIZE_M: cutlass.Constexpr[int],
    BLOCK_SIZE_N: cutlass.Constexpr[int],
    BLOCK_SIZE_K: cutlass.Constexpr[int],
    FORCE_N_MAJOR: cutlass.Constexpr[bool],
    NUM_N_CLUSTERS: cutlass.Constexpr[int],
    SWAP_MN: cutlass.Constexpr[bool],
    M_SUBTILES: cutlass.Constexpr[int] = 1,
    MIDDLE: cutlass.Constexpr[bool] = False,
):
    """Linear tile counts ``(tiles of experts [0, split group), all tiles)``.

    Uses the same per-expert grid as ``GroupedProblemVisitor`` so the split
    falls exactly on an expert boundary of its linear tile index.
    """
    from .grouped_problem_visitor import _group_sizes, _tile_grid

    split_group = ld_split_group(split_sizes, G, SPLIT_GROUP, MIDDLE)
    split = Int32(0)
    total = Int32(0)
    for g in cutlass.range(G, unroll=1):
        m_size, n_size, k_size = _group_sizes(
            split_sizes, g, M, N, K, problem_type, SWAP_MN
        )
        _, _, _, num_tiles = _tile_grid(
            m_size,
            n_size,
            k_size,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            FORCE_N_MAJOR,
            NUM_N_CLUSTERS,
            SWAP_MN,
        )
        num_tiles = num_tiles * Int32(M_SUBTILES)
        if g < split_group:
            split += num_tiles
        total += num_tiles
    return split, total


@cute.jit
def ld_fetch_warp_tile_batch(
    mWorkCounter: cute.Tensor,
    warp_lane: Int32,
    BATCH: cutlass.Constexpr[int],
    die: Int32,
    split: Int32,
    total: Int32,
):
    """Batched variant of ``ld_preferred_fetch`` for one warp: ``(start, end)``.

    Each counter hands out batches of ``BATCH`` items inside its die's range;
    a batch never crosses the die boundary, so every item is produced exactly
    once. ``(total, total)`` means both ranges are exhausted.
    """
    start = total
    end = total
    if warp_lane == Int32(0):
        ptr = cute.recast_ptr(mWorkCounter.iterator, dtype=cutlass.Uint32)
        own_n = split
        own_base = Int32(0)
        oth_base = split
        if die != Int32(0):
            own_n = total - split
            own_base = split
            oth_base = Int32(0)
        oth_n = total - own_n
        own_nb = (own_n + Int32(BATCH - 1)) // Int32(BATCH)
        oth_nb = (oth_n + Int32(BATCH - 1)) // Int32(BATCH)
        own = Int32(
            cute.arch.atomic_add(
                ptr + die, cutlass.Uint32(1), sem="relaxed", scope="gpu"
            )
        )
        if own < own_nb:
            start = own_base + own * Int32(BATCH)
            end = cutlass.min(start + Int32(BATCH), own_base + own_n)
        else:
            oth = Int32(
                cute.arch.atomic_add(
                    ptr + (Int32(1) - die),
                    cutlass.Uint32(1),
                    sem="relaxed",
                    scope="gpu",
                )
            )
            if oth < oth_nb:
                start = oth_base + oth * Int32(BATCH)
                end = cutlass.min(start + Int32(BATCH), oth_base + oth_n)
    start = cute.arch.shuffle_sync(start, Int32(0))
    end = cute.arch.shuffle_sync(end, Int32(0))
    return start, end
