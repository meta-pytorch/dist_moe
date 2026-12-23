# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Die placement for GPUs with two dies (``Config.die_placement``).

On a GPU with two locality domains (dies), each die reaches its own HBM faster
than the other die's. Die placement keeps the four staged MXFP8 training
kernels (forward and backward dispatch and combine) on memory attached to the
die that works on it:

* Every call splits its received rows at R0, the expert boundary closest to
  the middle row (``kernels.locality.ld_split_group``). Die 0's SMs take the
  work of rows below R0 first, die 1's SMs the rest, and either die steals
  the other's leftovers.
* The activation buffer is one virtual range whose physical pages are fixed
  when it is allocated: ordinary memory for everything that is not read row
  by row, plus *die pairs* for the row operands. A pair is die-0 memory
  immediately followed by die-1 memory; the planner puts an operand's first
  R0 rows just below the pair's boundary and the rest just above it, so the
  kernels keep their usual addressing. Nothing is voted, remapped or synced
  to the host while training runs, and CUDA graph capture is unaffected.

Pairs hold the row slot (x, h2, grad_h3 and dxy rows), its scale factors,
grad_h2, a recomputed h1 and, when every activation slot holds one MoE layer,
the saved h1. Column copies, saved h3 and slot inputs stay in ordinary memory.
Expert weights are placed only on request:
``prepare_block_scaled_weight(..., die_split=True)`` allocates the prepared
MXFP8 qdata and scales with experts ``[0, E/2)`` on die 0 and the rest on die 1
(``empty_die_split``).

Every pair holds the device scratch capacity (``Config.device_scratch_capacity_factor``).
With host-backed scratch (``Config.vmm``) a pinned host section sits between
the activation slots and the scratch, exactly where the ordinary VMM layout
puts it. A call that receives more rows than the pairs hold is planned as with
placement off for that call: its operands fill the scratch from the top down,
through the die sections and into host memory. That call is correct but not
die-local; the next call that fits uses the pairs again.
"""

import dataclasses
import functools
import logging
import math
import threading
from typing import Any, Callable

import torch

from ._activation_buffer import _align_bytes, ModelConfig
from ._activation_buffer_planner_kernel import (
    DIE_CAPACITY_ROWS,
    DIE_GRAD_H2_PAIR,
    DIE_H1_PAIR,
    DIE_ROW_Q_PAIR,
    DIE_ROW_SCALE_PAIR,
    DIE_SCRATCH_BASE,
    DIE_SCRATCH_TOP,
    DIE_SLOTS,
)

logger = logging.getLogger(__name__)

# Activation buffers (by data pointer) that use die placement.
_DIE_BUFFERS: dict[int, int] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Device queries
# ---------------------------------------------------------------------------


def locality_domain_count(device: int) -> int:
    """Number of dies (locality domains) a GPU reports; 1 when unknown."""
    from ._vmm import locality_domain_count as count

    return count(device)


def usable(device: int, num_local_experts: int) -> bool:
    """Whether die placement can split work on this GPU for this expert count."""
    return num_local_experts >= 2 and locality_domain_count(device) == 2


@functools.cache
def sm_die_mask(device: int) -> tuple[int, ...]:
    """Measure this GPU's SM -> die map: 8 x 32-bit words, bit s set = SM s on die 1.

    Runs a tiny kernel that records ``%smid`` on a green context of each
    locality domain. SMs outside both domains' groups count as die 0.
    """
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as drv
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import from_dlpack
    from cutlass.cutlass_dsl import dsl_user_op, T

    def ck(result: Any, what: str) -> Any:
        err = result[0] if isinstance(result, tuple) else result
        if err != drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{what}: {err}")
        if isinstance(result, tuple):
            return result[1] if len(result) == 2 else result[1:]
        return None

    @dsl_user_op
    def _smid(*, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                T.i32(),
                [],
                "mov.u32 $0, %smid;",
                "=r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @dsl_user_op
    def _sleep(ns, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Uint32(ns).ir_value(loc=loc, ip=ip)],
            "nanosleep.u32 $0;",
            "r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @cute.kernel
    def _record(out: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if tidx == 0:
            _sleep(20000)
            out[bidx] = _smid()

    @cute.jit
    def _launch(out: cute.Tensor, stream):
        _record(out).launch(grid=[8192, 1, 1], block=[32, 1, 1], stream=stream)

    out = torch.full((8192,), -1, dtype=torch.int32, device=f"cuda:{device}")
    fn = cute.compile(
        _launch,
        from_dlpack(out),
        drv.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    full = ck(
        drv.cuDeviceGetDevResource(
            device, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        ),
        "device SM resource",
    )
    flags = drv.CUdevSmResourceGroup_flags
    params = []
    for die in range(2):
        group = drv.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
        group.smCount = 0
        group.flags = int(flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID)
        group.localityDomainId = die
        params.append(group)
    split = drv.cuDevSmResourceSplit(2, full, 0, params)
    ck(split[0], "SM resource split")
    seen: list[set[int]] = []
    for resource in split[1][:2]:
        desc = ck(drv.cuDevResourceGenerateDesc([resource], 1), "resource desc")
        green = ck(
            drv.cuGreenCtxCreate(
                desc, device, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
            ),
            "green context",
        )
        stream = ck(
            drv.cuGreenCtxStreamCreate(
                green, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
            ),
            "green stream",
        )
        out.fill_(-1)
        torch.cuda.synchronize(device)
        fn(from_dlpack(out), drv.CUstream(int(stream)))
        ck(drv.cuStreamSynchronize(stream), "stream sync")
        seen.append({int(s) for s in out.tolist() if s >= 0})
        ck(drv.cuStreamDestroy(stream), "stream destroy")
        ck(drv.cuGreenCtxDestroy(green), "green context destroy")
    if seen[0] & seen[1]:
        raise RuntimeError("locality domains share SMs")
    words = [0] * 8
    for sm in seen[1]:
        words[sm // 32] |= 1 << (sm % 32)
    logger.info(
        "die placement: device %d has %d SMs on die 0 and %d on die 1",
        device,
        len(seen[0]),
        len(seen[1]),
    )
    return tuple(words)


# ---------------------------------------------------------------------------
# Die-aware launches of the staged training kernels
# ---------------------------------------------------------------------------


def register_buffer(buffer: torch.Tensor) -> None:
    """Mark a die-placed activation buffer; staged kernels launch die-aware on it."""
    with _lock:
        _DIE_BUFFERS[buffer.data_ptr()] = buffer.device.index


def unregister_buffer(buffer: torch.Tensor) -> None:
    """Forget a die-placed activation buffer (its context is closing)."""
    with _lock:
        _DIE_BUFFERS.pop(buffer.data_ptr(), None)


def is_die_buffer(buffer: torch.Tensor | None) -> bool:
    """Whether ``buffer`` is a registered die-placed activation buffer."""
    return buffer is not None and buffer.data_ptr() in _DIE_BUFFERS


def die_aware(fn: Callable) -> Callable:
    """Wrap a staged kernel entry point: launch die-aware on a die-placed buffer.

    The split group is chosen inside the kernel for every call (the expert
    boundary closest to the middle row), matching the planner's R0.
    """

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        buffer = kwargs.get("activation_buffer")
        if not is_die_buffer(buffer):
            return fn(*args, **kwargs)
        from .kernels.locality import ld_split_groups

        device = buffer.device.index
        # split_group=1 only enables the die-aware path; MIDDLE picks the split.
        with ld_split_groups(1, sm_ld_mask=sm_die_mask(device), middle_split=True):
            return fn(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------------------------
# Buffer layout
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DiePair:
    """Die-0 memory ``[start, boundary)`` followed by die-1 memory ``[boundary, end)``."""

    start: int
    boundary: int
    end: int


@dataclasses.dataclass(frozen=True)
class DieLayout:
    """Byte layout of a die-placed activation buffer.

    Every slot keeps its ordinary part (saved inputs, column copies, h3) and,
    for single-layer slots, an h1 pair. Scratch starts at ``scratch_base`` with
    the host section (``host_bytes``, zero without host-backed scratch), then
    an ordinary part (column copies) followed by the h1, grad_h2, row-scale and
    row pairs. The row-scale pair sits just below the row pair because the
    kernels' range check covers the scales' full reserved extent, which may run
    past the scale pair. Every pair holds ``capacity_rows`` rows.
    """

    granule: int
    activation_slot_bytes: int
    slot_starts: tuple[int, ...]
    slot_general_ends: tuple[int, ...]
    slot_pairs: tuple[DiePair, ...] | None
    scratch_base: int
    host_bytes: int
    capacity_rows: int
    scratch_general_end: int
    h1: DiePair
    grad_h2: DiePair
    row_scale: DiePair
    row: DiePair
    total_bytes: int

    def table(self) -> list[int]:
        """Planner layout table (see ``_activation_buffer_planner_kernel``)."""
        table = [0] * (DIE_SLOTS + 4 * len(self.slot_starts))
        table[DIE_SCRATCH_BASE] = self.scratch_base
        table[DIE_CAPACITY_ROWS] = self.capacity_rows
        table[DIE_SCRATCH_TOP] = self.total_bytes
        for index, pair in (
            (DIE_H1_PAIR, self.h1),
            (DIE_GRAD_H2_PAIR, self.grad_h2),
            (DIE_ROW_SCALE_PAIR, self.row_scale),
            (DIE_ROW_Q_PAIR, self.row),
        ):
            table[index : index + 3] = [pair.start, pair.boundary, pair.end]
        for k, end in enumerate(self.slot_general_ends):
            pair = self.slot_pairs[k] if self.slot_pairs is not None else None
            table[DIE_SLOTS + 4 * k : DIE_SLOTS + 4 * k + 4] = (
                [end, pair.start, pair.boundary, pair.end]
                if pair is not None
                else [end, -1, -1, -1]
            )
        return table

    def sections(self) -> list[tuple[int, str]]:
        """Physical sections in address order: ``(bytes, "device"|"host"|"die0"|"die1")``."""
        out: list[tuple[int, str]] = []
        for k, start in enumerate(self.slot_starts):
            out.append((self.slot_general_ends[k] - start, "device"))
            if self.slot_pairs is not None:
                pair = self.slot_pairs[k]
                out += [
                    (pair.boundary - pair.start, "die0"),
                    (pair.end - pair.boundary, "die1"),
                ]
        if self.host_bytes:
            out.append((self.host_bytes, "host"))
        general_start = self.scratch_base + self.host_bytes
        out.append((self.scratch_general_end - general_start, "device"))
        for pair in (self.h1, self.grad_h2, self.row_scale, self.row):
            out += [
                (pair.boundary - pair.start, "die0"),
                (pair.end - pair.boundary, "die1"),
            ]
        assert sum(size for size, _ in out) == self.total_bytes
        return out

    def die_bytes(self) -> int:
        """Bytes in die sections (half on each die)."""
        return sum(
            size for size, kind in self.sections() if kind not in ("device", "host")
        )


def _ceil(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _slot_rows(model_config: ModelConfig, slot_bytes: int, capacity: int) -> int:
    """Largest padded row count whose saved layer state fits one slot."""
    step = 128
    low, high = 0, _ceil(capacity, step) // step
    while low < high:
        mid = (low + high + 1) // 2
        if model_config._blockscaled_no_recompute_saved_size(mid * step) <= slot_bytes:
            low = mid
        else:
            high = mid - 1
    return low * step


def plan_die_layout(
    model_config: ModelConfig,
    *,
    num_activation_slots: int,
    activation_slot_bytes: int,
    scratch_bytes: int,
    layers_per_slot: int,
    granule: int,
    host_bytes: int = 0,
) -> DieLayout:
    """Lay out a die-placed buffer with the same pieces as the ordinary one.

    Each piece is sized by the planner's own formulas at the device capacity
    (``model_config.max_recv_tokens``). A pair gives each die half of the
    piece, rounded up to whole granules, so the total grows by at most a few
    granules over the ordinary layout.

    Args:
        model_config: Static planner geometry (block-scaled).
        num_activation_slots: Activation slots N.
        activation_slot_bytes: Ordinary bytes per slot (the planner's recompute
            decision keeps using this value).
        scratch_bytes: Ordinary scratch bytes.
        layers_per_slot: MoE layers sharing one slot; saved h1 gets a pair only
            when this is 1.
        granule: VMM granularity (2 MiB on current GPUs).
        host_bytes: Host-backed overflow scratch (``MemoryPlan.host_scratch_bytes``),
            placed between the slots and the scratch; 0 without ``Config.vmm``.

    Returns:
        The die layout.
    """
    storage = model_config.blockscaled_storage
    assert storage is not None
    capacity = model_config.max_recv_tokens
    hidden, inter = model_config.hidden_dim, model_config.intermediate_dim
    elem = model_config.element_size

    def pair_at(start: int, size: int) -> DiePair:
        side = _ceil(-(-size // 2), granule)
        return DiePair(start, start + side, start + 2 * side)

    h1_bytes = _align_bytes(capacity * 2 * inter * elem)
    grad_h2_bytes = _align_bytes(capacity * inter * elem)
    row_bytes = max(
        storage.row_quant_sizes(capacity, dim)[0] for dim in (hidden, inter, 2 * inter)
    )
    scale_cols = -(-2 * inter // storage.sf_vec_size)
    row_scale_bytes = _align_bytes(capacity * scale_cols * storage.scale_element_size)
    general_scratch = sum(
        storage.col_quant_size(capacity, dim)
        for dim in (hidden, inter, hidden, 2 * inter)
    )

    slot_starts: list[int] = []
    slot_ends: list[int] = []
    slot_pairs: list[DiePair] = []
    cursor = 0
    with_pairs = layers_per_slot == 1
    slot_h1 = 0
    if with_pairs:
        rows = _slot_rows(model_config, activation_slot_bytes, capacity)
        slot_h1 = _align_bytes(rows * 2 * inter * elem)
    for _ in range(num_activation_slots):
        slot_starts.append(cursor)
        general = _ceil(max(activation_slot_bytes - slot_h1, granule), granule)
        cursor += general
        slot_ends.append(cursor)
        if with_pairs:
            pair = pair_at(cursor, max(slot_h1, granule))
            slot_pairs.append(pair)
            cursor = pair.end

    scratch_base = cursor
    host = _ceil(host_bytes, granule)
    cursor += host
    pair_bytes = sum(
        2 * _ceil(-(-size // 2), granule)
        for size in (h1_bytes, grad_h2_bytes, row_scale_bytes, row_bytes)
    )
    general = _ceil(max(general_scratch, scratch_bytes - pair_bytes, granule), granule)
    cursor += general
    scratch_general_end = cursor
    h1 = pair_at(cursor, h1_bytes)
    grad_h2 = pair_at(h1.end, grad_h2_bytes)
    row_scale = pair_at(grad_h2.end, row_scale_bytes)
    row = pair_at(row_scale.end, row_bytes)
    return DieLayout(
        granule=granule,
        activation_slot_bytes=activation_slot_bytes,
        slot_starts=tuple(slot_starts),
        slot_general_ends=tuple(slot_ends),
        slot_pairs=tuple(slot_pairs) if with_pairs else None,
        scratch_base=scratch_base,
        host_bytes=host,
        capacity_rows=capacity,
        scratch_general_end=scratch_general_end,
        h1=h1,
        grad_h2=grad_h2,
        row_scale=row_scale,
        row=row,
        total_bytes=row.end,
    )


def allocate_buffer(
    layout: DieLayout, device: torch.device
) -> tuple[torch.Tensor, Any]:
    """Allocate the byte buffer for ``layout`` with die-backed sections.

    Returns:
        The uint8 buffer and the PyTorch memory pool that owns it.
    """
    from ._vmm import configured_vmm_pool, Location, SectionSpec

    kinds = {
        "device": Location.DEVICE,
        "host": Location.HOST,
        "die0": Location.DIE0,
        "die1": Location.DIE1,
    }
    sections = [SectionSpec(size, kinds[kind]) for size, kind in layout.sections()]
    with configured_vmm_pool(sections) as pool:
        with torch.cuda.use_mem_pool(pool):
            buffer = torch.empty(layout.total_bytes, dtype=torch.uint8, device=device)
    return buffer, pool


# ---------------------------------------------------------------------------
# Expert weights
# ---------------------------------------------------------------------------

# Below this many bytes in all, operands stay in ordinary memory: PyTorch backs
# a pool request under 10 MiB with a 20 MiB segment, and so little weight data
# gains nothing from placement.
MIN_DIE_SPLIT_BYTES = 16 << 20


def die_split_layout(
    sizes: list[int], groups: int, granule: int
) -> tuple[list[tuple[int, str]], list[int], int]:
    """Lay out expert-major tensors so each one's first half of groups is on die 0.

    Every tensor gets a die-0 section and then a die-1 section, both whole
    granules, and starts where its groups ``[0, groups // 2)`` end exactly at
    the boundary between the two.

    Args:
        sizes: Byte size of each tensor; each a multiple of ``groups``.
        groups: Number of experts (equal-sized leading slices) per tensor.
        granule: Die allocation granularity.

    Returns:
        ``(size, "die0" | "die1")`` sections in address order, each tensor's
        byte offset in the allocation, and the allocation's total bytes.

    Raises:
        ValueError: If there are fewer than two groups or a size is not a
            multiple of ``groups``.
    """
    if groups < 2:
        raise ValueError("die split needs at least two groups")
    sections: list[tuple[int, str]] = []
    offsets: list[int] = []
    base = 0
    for nbytes in sizes:
        if nbytes <= 0 or nbytes % groups:
            raise ValueError(f"{nbytes} bytes do not split into {groups} groups")
        first = (groups // 2) * (nbytes // groups)
        die0 = _ceil(first, granule)
        die1 = _ceil(nbytes - first, granule)
        sections += [(die0, "die0"), (die1, "die1")]
        offsets.append(base + die0 - first)
        base += die0 + die1
    return sections, offsets, base


def empty_die_split(
    specs: list[tuple[tuple[int, ...], torch.dtype]],
    groups: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], Any] | None:
    """Allocate expert-major tensors with groups ``[0, groups // 2)`` on die 0.

    The tensors share one allocation from a new memory pool, laid out by
    ``die_split_layout``. Their contents are uninitialized. Keep the pool
    for as long as the tensors: its memory goes back to the driver once the
    pool and the tensors are gone.

    Args:
        specs: ``(shape, dtype)`` of each tensor; dimension 0 of each is a
            multiple of ``groups`` and holds the groups in order.
        groups: Number of experts per tensor.
        device: CUDA device.

    Returns:
        The tensors and the pool that owns their memory, or None (nothing
        allocated) on a GPU without two dies, with fewer than two groups, or
        when the tensors hold fewer than ``MIN_DIE_SPLIT_BYTES`` in all.
    """
    from ._vmm import (
        configured_vmm_pool,
        die_allocation_granularity,
        Location,
        SectionSpec,
    )

    sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in specs]
    if (
        groups < 2
        or sum(sizes) < MIN_DIE_SPLIT_BYTES
        or locality_domain_count(device.index) != 2
    ):
        return None
    sections, offsets, total = die_split_layout(
        sizes, groups, die_allocation_granularity(device.index)
    )
    kinds = {"die0": Location.DIE0, "die1": Location.DIE1}
    with configured_vmm_pool(
        [SectionSpec(size, kinds[kind]) for size, kind in sections]
    ) as pool:
        with torch.cuda.use_mem_pool(pool, device=device):
            buffer = torch.empty(total, dtype=torch.uint8, device=device)
    tensors = [
        buffer[offset : offset + nbytes].view(dtype).view(shape)
        for (shape, dtype), offset, nbytes in zip(specs, offsets, sizes)
    ]
    return tensors, pool
