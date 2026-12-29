# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in the repository root.

"""Peer BF16 gather with per-expert amax."""

import torch
import triton
import triton.language as tl

from .primitives import DEFAULT_SIGN_VECTOR, WEIGHT_AMAX_PARTITIONS, _get_rht_buffer
from ..triton.fp_math import max_propagate_nan


@triton.jit
def _weight_amax_partials(
    W13,
    W2,
    OUT_13,
    OUT_2,
    EXPERTS_13: tl.constexpr,
    SIZE_13: tl.constexpr,
    SIZE_2: tl.constexpr,
    PARTITIONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0)
    part = tl.program_id(1)
    if group < EXPERTS_13:
        weight = W13 + group.to(tl.int64) * SIZE_13
        size = SIZE_13
    else:
        weight = W2 + (group - EXPERTS_13).to(tl.int64) * SIZE_2
        size = SIZE_2

    # Sign-cleared BF16 bits order positive values, infinity, and NaNs.
    # Every CTA overwrites its own partial on every replay.
    lanes = tl.arange(0, BLOCK)
    partial = tl.full((BLOCK,), 0, tl.uint16)
    for start in range(part * BLOCK, size, PARTITIONS * BLOCK):
        indices = start + lanes
        values = tl.load(weight + indices, indices < size, other=0)
        bits = values.to(tl.uint16, bitcast=True) & 0x7FFF
        partial = tl.maximum(partial, bits)
    maximum = (tl.max(partial, 0).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    if group < EXPERTS_13:
        tl.store(OUT_13 + group * PARTITIONS + part, maximum)
    else:
        tl.store(OUT_2 + (group - EXPERTS_13) * PARTITIONS + part, maximum)


def weight_amax_partials(w13, w2):
    """Make disjoint per-expert partial maxima for both weight quantizers."""
    experts_13, m13, n13 = w13.shape
    experts_2, m2, n2 = w2.shape
    partitions = WEIGHT_AMAX_PARTITIONS
    partials_13 = w13.new_empty((experts_13, partitions), dtype=torch.float32)
    partials_2 = w2.new_empty((experts_2, partitions), dtype=torch.float32)
    _weight_amax_partials[(experts_13 + experts_2, partitions)](
        w13,
        w2,
        partials_13,
        partials_2,
        experts_13,
        m13 * n13,
        m2 * n2,
        partitions,
        8192,
        num_warps=8,
    )
    return partials_13, partials_2


@triton.jit
def _prepare_amax(
    OUT,
    ROW_AMAX,
    COL_AMAX,
    ENDS,
    PTRS,
    CONDITION,
    RHT,
    D: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOKEN_BLOCKS: tl.constexpr,
):
    if CONDITION is not None:
        if tl.load(CONDITION) == 0:
            return
    live = tl.load(ENDS + GROUPS - 1).to(tl.int64)
    token_base = tl.program_id(0) * (16 * TOKEN_BLOCKS)
    if token_base >= live:
        return
    group = tl.full((), 0, tl.int32)
    for g in tl.static_range(GROUPS - 1):
        group += (token_base >= tl.load(ENDS + g)).to(tl.int32)
    raw_max = tl.full((), 0.0, tl.float32)
    col_max = tl.full((), 0.0, tl.float32)
    # Large-capacity launches reuse MMA resources over a full 128-token tile
    # and reduce contended per-expert atomics by eight.
    for step in range(TOKEN_BLOCKS):
        t = (token_base + step * 16 + tl.arange(0, 16)).to(tl.int64)
        d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (t[:, None] < live) & (d[None, :] < D)
        address = tl.load(PTRS + t, t < live, other=0)
        v = tl.load(
            address[:, None].to(tl.pointer_type(tl.bfloat16)) + d[None, :],
            mask=mask & (address[:, None] != 0),
            other=0,
        )
        tl.store(OUT + t[:, None] * D + d[None, :], v, mask)
        hrow = tl.arange(0, 16)
        hcol = tl.arange(0, 16)
        h = tl.load(RHT + hrow[:, None] * 16 + hcol[None, :])
        transformed = tl.dot(h, v).to(tl.bfloat16).to(tl.float32)
        raw = tl.abs(v.to(tl.float32))
        col = tl.abs(transformed)
        tile_raw_max = tl.reduce(
            tl.reduce(raw, 0, max_propagate_nan), 0, max_propagate_nan
        )
        tile_col_max = tl.reduce(
            tl.reduce(col, 0, max_propagate_nan), 0, max_propagate_nan
        )
        raw_max = max_propagate_nan(raw_max, tile_raw_max)
        col_max = max_propagate_nan(col_max, tile_col_max)
    # Positive IEEE bit ordering preserves the retained unsigned atomic max,
    # including NaN poisoning across CTAs (a floating atomic max drops NaNs).
    tl.atomic_max(
        (ROW_AMAX + group).to(tl.pointer_type(tl.uint32)),
        raw_max.to(tl.uint32, bitcast=True),
    )
    tl.atomic_max(
        (COL_AMAX + group).to(tl.pointer_type(tl.uint32)),
        col_max.to(tl.uint32, bitcast=True),
    )


def prepare_amax(rows, dim, ends, *, pointers, col_amax, row_amax, condition=None):
    """Gather BF16 peer rows and reduce raw/post-RHT amax in the same kernel.

    Null peer rows become zeros. Each CTA stays within one 128-aligned expert;
    received rows and the optional recomputation predicate stay device-selected
    during replay. Unused output capacity remains uninitialized. The returned
    BF16 tensor feeds quantization after both full-expert reductions complete.
    Supply zeroed `col_amax` and `row_amax` accumulators.
    """
    out = torch.empty((rows, dim), dtype=torch.bfloat16, device=ends.device)
    rht = _get_rht_buffer(DEFAULT_SIGN_VECTOR, ends.device.index)
    # Small capacities favor more CTAs; large ones amortize MMA setup and
    # per-expert atomic reductions over a full 128-token tile.
    token_blocks = 8 if rows >= 8192 else 1
    block_d = 256 if token_blocks == 8 else 128
    _prepare_amax[(triton.cdiv(rows, 16 * token_blocks), triton.cdiv(dim, block_d))](
        out,
        row_amax,
        col_amax,
        ends,
        pointers,
        condition,
        rht,
        dim,
        ends.numel(),
        block_d,
        token_blocks,
        num_warps=4,
    )
    return out
