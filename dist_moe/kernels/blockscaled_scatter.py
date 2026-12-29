# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in the repository root.

"""Shared block-scaled GEMM epilogue scatter geometry and memory stores."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir


@cute.jit
def scatter_blockscaled_epilogue(
    tidx: cutlass.Int32,
    sC: cute.Tensor,
    row_ptrs: cute.Pointer,
    tile_m_idx: cutlass.Int32,
    tile_n_idx: cutlass.Int32,
    mma_m_idx: cutlass.Constexpr[int],
    mma_n_idx: cutlass.Constexpr[int],
    subtile_idx: cutlass.Constexpr[int],
    NUM_MMA_ATOMS_M: cutlass.Constexpr[int],
    NUM_MMA_ATOMS_N: cutlass.Constexpr[int],
    cm_start: cutlass.Int32,
    m_size: cutlass.Int32,
    n_size: cutlass.Int32,
    elem_size_bytes_c: cutlass.Constexpr[int],
    cluster_cta_rank: cutlass.Int32,
    *,
    block_size_m: cutlass.Constexpr[int],
    block_size_n: cutlass.Constexpr[int],
    num_ctas: cutlass.Constexpr[int],
    epilogue_threads: cutlass.Constexpr[int],
    swap_ab: cutlass.Constexpr[bool],
    cached_rows: cutlass.Constexpr[bool],
    full_hidden_tiles: cutlass.Constexpr[bool] = False,
) -> None:
    """Scatter a BF16/FP16/FP32 epilogue tile through routed row pointers.

    ``cached_rows`` uses stage-local SMEM pointers with null entries for padded
    rows and requires contiguous hidden vectors in SMEM. Otherwise ``row_ptrs``
    is the global logical row table and values are gathered from an arbitrary
    SMEM layout. Both modes preserve their existing 16-byte stores and policies.
    All choices are compile-time; callers retain barriers and pointer staging.
    """
    EPILOGUE_M: cutlass.Constexpr[int] = cute.size(sC.shape, mode=[0])
    EPILOGUE_N: cutlass.Constexpr[int] = cute.size(sC.shape, mode=[1])
    ATOM_M: cutlass.Constexpr[int] = block_size_m // NUM_MMA_ATOMS_M
    ATOM_CTA_M: cutlass.Constexpr[int] = ATOM_M // num_ctas
    N_ATOM_SPAN: cutlass.Constexpr[int] = block_size_n // NUM_MMA_ATOMS_N
    # One 128-bit (16-byte) store per lane -> elements per vector chunk.
    ELEMS_PER_VEC: cutlass.Constexpr[int] = 16 // elem_size_bytes_c

    # Hidden is the vectorized GMEM axis; SWAP_AB makes it kernel-M,
    # otherwise kernel-N. The SMEM layout may use a different major axis.
    if cutlass.const_expr(swap_ab):
        TOKEN_DIM: cutlass.Constexpr[int] = EPILOGUE_N
        HIDDEN_DIM: cutlass.Constexpr[int] = EPILOGUE_M
    else:
        TOKEN_DIM: cutlass.Constexpr[int] = EPILOGUE_M
        HIDDEN_DIM: cutlass.Constexpr[int] = EPILOGUE_N

    CHUNKS_PER_ROW: cutlass.Constexpr[int] = HIDDEN_DIM // ELEMS_PER_VEC
    if cutlass.const_expr(CHUNKS_PER_ROW > epilogue_threads):
        raise ValueError(
            "fused combine epilogue has more 16-byte chunks per row "
            "than epilogue threads"
        )
    ROWS_PER_PASS: cutlass.Constexpr[int] = epilogue_threads // CHUNKS_PER_ROW
    if cutlass.const_expr(TOKEN_DIM % ROWS_PER_PASS != 0):
        raise ValueError(
            "fused combine scatter requires TOKEN_DIM to be a multiple of ROWS_PER_PASS"
        )
    NUM_ROW_PASSES: cutlass.Constexpr[int] = TOKEN_DIM // ROWS_PER_PASS
    chunk = tidx % CHUNKS_PER_ROW
    token_lane = tidx // CHUNKS_PER_ROW
    local_hidden = chunk * cutlass.Int32(ELEMS_PER_VEC)

    for row_pass in cutlass.range_constexpr(NUM_ROW_PASSES):
        local_token = token_lane + cutlass.Int32(row_pass * ROWS_PER_PASS)
        # Map the (token, hidden) lane to kernel (M, N) locals, then to
        # global coords with the fixed per-axis formulas.
        if cutlass.const_expr(swap_ab):
            m_local = local_hidden
            n_local = local_token
        else:
            m_local = local_token
            n_local = local_hidden
        m_global = (
            tile_m_idx * cutlass.Int32(block_size_m)
            + cutlass.Int32(mma_m_idx * ATOM_M)
            + cluster_cta_rank * cutlass.Int32(ATOM_CTA_M)
            + m_local
        )
        n_global = (
            tile_n_idx * cutlass.Int32(block_size_n)
            + cutlass.Int32(mma_n_idx * N_ATOM_SPAN)
            + cutlass.Int32(subtile_idx * EPILOGUE_N)
            + n_local
        )
        if cutlass.const_expr(swap_ab):
            hidden_global = m_global
            hidden_limit = m_size
        else:
            hidden_global = n_global
            hidden_limit = n_size

        token_global = n_global if cutlass.const_expr(swap_ab) else m_global
        token_limit = n_size if cutlass.const_expr(swap_ab) else m_size
        token_in_bounds = cutlass.Boolean(True)
        if cutlass.const_expr(not cached_rows):
            token_in_bounds = token_global < token_limit
        chunk_in_bounds = cutlass.Boolean(True)
        if cutlass.const_expr(not full_hidden_tiles):
            chunk_in_bounds = (
                hidden_global + cutlass.Int32(ELEMS_PER_VEC) <= hidden_limit
            )
        if token_in_bounds and chunk_in_bounds:
            if cutlass.const_expr(cached_rows):
                peer_base_i64 = cute.arch.load(
                    row_ptrs + local_token, cutlass.Int64, ss="cta"
                )
            else:
                peer_base_i64 = cute.arch.load(
                    row_ptrs + cm_start + token_global, cutlass.Int64
                )
            if peer_base_i64 != cutlass.Int64(0):
                if cutlass.const_expr(cached_rows):
                    ptr_vec = cute.recast_ptr(
                        sC.iterator + cute.crd2idx((m_local, n_local), sC.layout),
                        dtype=cutlass.Uint32,
                    )
                    vec = cute.arch.load(
                        ptr_vec,
                        ir.VectorType.get([4], cutlass.Uint32.mlir_type),
                        ss="cta",
                    )
                    dst_addr = peer_base_i64 + cutlass.Int64(
                        hidden_global
                    ) * cutlass.Int64(elem_size_bytes_c)
                    cute.arch.store(
                        cute.make_ptr(cutlass.Uint32, dst_addr, cute.AddressSpace.gmem),
                        vec,
                        cop="cg",
                    )
                else:
                    # The ordinary GEMM's SMEM layout need not make hidden
                    # contiguous. Gather the logical vector before its peer store.
                    values = cute.make_rmem_tensor((ELEMS_PER_VEC,), sC.element_type)
                    for v in cutlass.range_constexpr(ELEMS_PER_VEC):
                        if cutlass.const_expr(swap_ab):
                            values[v] = sC[m_local + v, n_local]
                        else:
                            values[v] = sC[m_local, n_local + v]
                    dst_addr = peer_base_i64 + cutlass.Int64(
                        hidden_global
                    ) * cutlass.Int64(elem_size_bytes_c)
                    dst = cute.make_tensor(
                        cute.make_ptr(
                            sC.element_type,
                            dst_addr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((ELEMS_PER_VEC,)),
                    )
                    cute.autovec_copy(values, dst)
