# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in the repository root.

"""Staged NVFP4 training producers backed by the ordinary activation planner.

Retained column operands include one FP32 dequantization factor per routed row
after their block scales. Only each nonempty expert's first entry is consumed.
The separate producer launches deliberately expose the full-expert amax barrier.
"""

from collections.abc import Callable
from typing import NamedTuple

import torch

from .kernels.activation_buffer import activation_buffer_placeholder
from .kernels.blockscaled_grouped_gemm import (
    NVFP4,
    _blockscaled_grouped_gemm,
    _DGRAD,
    _FPROP,
    _prepare_blockscaled_grouped_gemm,
    _WGRAD,
)
from .kernels.nvfp4_training.grouped import (
    _cutedsl_group_rht_amax_impl,
    _cutedsl_group_rht_quantize_row_col_impl,
)
from .kernels.nvfp4_training.preparation import prepare_amax, weight_amax_partials
from .kernels.nvfp4_training.primitives import (
    _cutedsl_group_weight_quantize_2d_impl,
    _cutedsl_pack_weight_pair,
)

from .kernels.triton.swiglu import swiglu_bwd, swiglu_fwd


def _validate_weight(weight):
    """Enforce the grouped weight quantizer's BF16 and tile-alignment contract."""
    if weight.ndim != 3 or weight.dtype != torch.bfloat16:
        raise ValueError("NVFP4 training weights must be grouped BF16 tensors")
    if not weight.is_cuda or not weight.is_contiguous():
        raise ValueError("NVFP4 training weights must be contiguous CUDA tensors")
    if weight.shape[1] % 128 or weight.shape[2] % 128:
        raise ValueError("NVFP4 training weight dimensions must be multiples of 128")


@torch.library.custom_op("dist_moe::prepare_nvfp4_training_weight", mutates_args=())
def prepare_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return both packed orientations and dequantization factors for BF16 weights."""
    _validate_weight(weight)
    amax = torch.linalg.vector_norm(
        weight, ord=float("inf"), dim=(-2, -1), dtype=torch.float32
    )
    packed = _cutedsl_group_weight_quantize_2d_impl(weight, amax)
    return _training_weight_views(weight, packed)


def prepare_weight_pair(w13, w2):
    """Share the amax scan and packing grid for compatible native weights."""
    _validate_weight(w13)
    _validate_weight(w2)
    amax13, amax2 = weight_amax_partials(w13, w2)
    packed13, packed2 = _cutedsl_pack_weight_pair(w13, w2, amax13, amax2)
    return _training_weight_views(w13, packed13), _training_weight_views(w2, packed2)


def _training_weight_views(weight, packed):
    """View the packed buffers in the layouts consumed by the training GEMMs."""
    row, row_sf, col, col_sf, factors = packed
    experts, rows, cols = weight.shape
    return (
        row.view(torch.float4_e2m1fn_x2),
        row_sf.view(experts * rows, cols // 16),
        col.view(torch.float4_e2m1fn_x2).transpose(1, 2),
        col_sf.view(experts * cols, rows // 16),
        factors,
    )


@prepare_weight.register_fake
def _prepare_weight_fake(weight):
    """Describe both orientations without executing CUDA quantization."""
    _validate_weight(weight)
    experts, rows, cols = weight.shape
    row = weight.new_empty((experts, rows, cols // 2), dtype=torch.float4_e2m1fn_x2)
    col = weight.new_empty((experts, cols, rows // 2), dtype=torch.float4_e2m1fn_x2)
    return (
        row,
        weight.new_empty((experts * rows, cols // 16), dtype=torch.float8_e4m3fn),
        col.transpose(1, 2),
        weight.new_empty((experts * cols, rows // 16), dtype=torch.float8_e4m3fn),
        weight.new_empty((experts,), dtype=torch.float32),
    )


def _quantize(
    x,
    splits,
    ends,
    arena,
    offsets,
    condition=None,
    stochastic=False,
    save_columns=True,
    amax=None,
    factors=None,
):
    """Quantize row and RHT-column operands using caller-provided expert ends."""
    groups = splits.numel()
    col_amax, row_amax = (
        _cutedsl_group_rht_amax_impl(x, ends, groups, conditional_execution=condition)
        if amax is None
        else amax
    )
    rng = None
    if stochastic:
        rng = torch.randint(0, 2**32, (2,), dtype=torch.int64, device=x.device)
    if factors is None:
        factors = torch.empty_like(row_amax)
    _, _, row, row_sf = _cutedsl_group_rht_quantize_row_col_impl(
        x,
        ends,
        row_amax,
        col_amax,
        groups,
        stochastic_rounding=stochastic,
        sr_rng=rng,
        sr_offsets_only=stochastic,
        use_fast_math=False,
        activation_buffer=arena,
        activation_offsets=offsets,
        save_columns=save_columns,
        conditional_execution=condition,
        row_factors=factors,
    )
    return row.view(torch.float4_e2m1fn_x2), row_sf.flatten(), factors


def _prepare_gemm(
    row,
    sf,
    factors,
    weight,
    weight_sf,
    weight_factors,
    splits,
    arena,
    offsets,
    *,
    num_sms=None,
    dgrad=False,
    condition=None,
    output_row_ptrs=None,
    nvfp4_metadata=None,
    nvfp4_swiglu_bwd=None,
    nvfp4_swiglu_bwd_fast_math=False,
):
    """Build the FP4 GEMM launches using GPU-planned operands."""
    if dgrad:
        weight = weight.transpose(1, 2).contiguous()
    c = None
    if output_row_ptrs is None:
        shape = (row.shape[0], weight.shape[1])
        c = activation_buffer_placeholder(arena, shape, torch.bfloat16)
    return _prepare_blockscaled_grouped_gemm(
        a=row,
        b=weight,
        sfa=sf,
        sfb=weight_sf.flatten(),
        c=c,
        format=NVFP4,
        split_sizes=splits,
        split_size_multiple_of=128,
        contraction_axes=(1, 2),
        problem_type=_DGRAD if dgrad else _FPROP,
        out_dtype=torch.bfloat16,
        num_sms=num_sms,
        use_device_tensormaps=True,
        activation_buffer=arena,
        activation_offsets=offsets[:5],
        a_global_scale_inv=factors,
        a_global_scale_inv_per_expert=True,
        b_global_scale_inv=weight_factors,
        output_row_ptrs=output_row_ptrs,
        conditional_execution=condition,
        nvfp4_metadata=nvfp4_metadata,
        nvfp4_swiglu_bwd=nvfp4_swiglu_bwd,
        nvfp4_swiglu_bwd_fast_math=nvfp4_swiglu_bwd_fast_math,
    )


class _PreparedActivationGemm(NamedTuple):
    c: torch.Tensor
    setup: Callable[[], None]
    gemm: Callable[[], None]
    ends: torch.Tensor
    amax: tuple[torch.Tensor, torch.Tensor]
    factors: torch.Tensor


def _prepare_quantized_gemm(
    rows,
    dim,
    weight,
    weight_sf,
    weight_factors,
    splits,
    arena,
    offsets,
    **gemm_kwargs,
) -> _PreparedActivationGemm:
    """Allocate metadata and operand views for the separately launched kernels."""
    row = activation_buffer_placeholder(arena, (rows, dim // 2), torch.float4_e2m1fn_x2)
    sf = activation_buffer_placeholder(arena, (rows * dim // 16,), torch.float8_e4m3fn)
    ends = torch.empty_like(splits, dtype=torch.int32)
    col_amax = torch.empty_like(ends, dtype=torch.float32)
    row_amax = torch.empty_like(col_amax)
    factors = torch.empty_like(row_amax)
    c, setup, gemm = _prepare_gemm(
        row,
        sf,
        factors,
        weight,
        weight_sf,
        weight_factors,
        splits,
        arena,
        offsets,
        nvfp4_metadata=(ends, col_amax, row_amax),
        **gemm_kwargs,
    )
    return _PreparedActivationGemm(c, setup, gemm, ends, (col_amax, row_amax), factors)


def dispatch(
    weight,
    weight_sf,
    splits,
    pointers,
    rows,
    arena,
    offsets,
    *,
    weight_factors,
    num_sms=None,
    condition=None,
    dgrad=False,
    save_columns=True,
):
    """Gather BF16 peers, quantize both orientations, and execute FPROP or DGRAD."""
    dim = weight.shape[-1] * 2 if not dgrad else weight.shape[1] * 2

    launch = _prepare_quantized_gemm(
        rows,
        dim,
        weight,
        weight_sf,
        weight_factors,
        splits,
        arena,
        offsets,
        num_sms=num_sms,
        condition=condition,
        dgrad=dgrad,
    )
    launch.setup()
    col_amax, row_amax = launch.amax
    x = prepare_amax(
        rows,
        dim,
        launch.ends,
        pointers=pointers,
        col_amax=col_amax,
        row_amax=row_amax,
        condition=condition,
    )
    _quantize(
        x,
        splits,
        launch.ends,
        arena,
        offsets,
        condition=condition,
        stochastic=dgrad,
        save_columns=save_columns,
        amax=launch.amax,
        factors=launch.factors,
    )
    launch.gemm()
    return launch.c


def combine(
    weight,
    weight_sf,
    weight_factors,
    splits,
    pointers,
    rows,
    arena,
    offsets,
    symm,
    num_output_tokens,
    *,
    backward=False,
    num_sms=None,
    condition=None,
    fast_math=False,
    clamped=False,
    alpha=1.702,
    limit=7.0,
    save_columns=True,
):
    """Produce SwiGLU forward/backward operands, run GEMM, and scatter peer rows."""
    dim = weight.shape[1] * 2 if backward else weight.shape[2] * 2
    x = torch.empty((rows, dim), device=arena.device, dtype=torch.bfloat16)
    fused_bwd = backward and not clamped

    launch = _prepare_quantized_gemm(
        rows,
        dim,
        weight,
        weight_sf,
        weight_factors,
        splits,
        arena,
        offsets,
        num_sms=num_sms,
        condition=condition,
        dgrad=backward,
        output_row_ptrs=pointers,
        nvfp4_swiglu_bwd=(x, offsets) if fused_bwd else None,
        nvfp4_swiglu_bwd_fast_math=fast_math if fused_bwd else False,
    )
    launch.setup()
    if backward and not fused_bwd:
        swiglu_bwd(
            offsets[5:6],
            offsets[6:7],
            dxy=x,
            activation_buffer=arena,
            output_in_activation_buffer=False,
            feature_dim=dim // 2,
            dtype=torch.bfloat16,
            fast_math=fast_math,
            clamped=clamped,
            alpha=alpha,
            limit=limit,
            num_recv_tokens=launch.ends[-1:],
        )
    elif not backward:
        swiglu_fwd(
            offsets[5:6],
            z=x,
            activation_buffer=arena,
            output_in_activation_buffer=False,
            feature_dim=dim,
            dtype=torch.bfloat16,
            fast_math=fast_math,
            clamped=clamped,
            alpha=alpha,
            limit=limit,
            conditional_execution=condition,
            num_recv_tokens=launch.ends[-1:],
        )
    _cutedsl_group_rht_amax_impl(
        x,
        launch.ends,
        splits.numel(),
        conditional_execution=condition,
        amax_buffers=launch.amax,
    )
    _quantize(
        x,
        splits,
        launch.ends,
        arena,
        offsets,
        condition=condition,
        stochastic=backward,
        save_columns=save_columns,
        amax=launch.amax,
        factors=launch.factors,
    )
    launch.gemm()
    return symm.local()[:num_output_tokens]


def wgrad(
    arena,
    offsets,
    splits,
    rows,
    dy_dim,
    x_dim,
    *,
    out=None,
    accumulate=False,
    out_dtype=torch.bfloat16,
    num_sms=None,
):
    """Compute FP4 WGRAD with expert-constant factors in the FP32 epilogue."""
    factors = torch.empty_like(splits, dtype=torch.float32)
    # Shapes describe capacity; GPU descriptors resolve the compact planned data.
    dy = (
        arena[: dy_dim * rows // 2].view(torch.float4_e2m1fn_x2).view(dy_dim, rows // 2)
    )
    x = arena[: x_dim * rows // 2].view(torch.float4_e2m1fn_x2).view(x_dim, rows // 2)
    sf_dy = arena[: dy_dim * rows // 16].view(torch.float8_e4m3fn)
    sf_x = arena[: x_dim * rows // 16].view(torch.float8_e4m3fn)
    return _blockscaled_grouped_gemm(
        a=dy,
        b=x,
        sfa=sf_dy,
        sfb=sf_x,
        c=out,
        format=NVFP4,
        split_sizes=splits,
        split_size_multiple_of=128,
        contraction_axes=(1, 1),
        problem_type=_WGRAD,
        out_dtype=out_dtype,
        num_sms=num_sms,
        output_accum=accumulate,
        use_device_tensormaps=True,
        activation_buffer=arena,
        activation_offsets=offsets[:5],
        b_global_scale_inv=factors,
        prepare_nvfp4_wgrad_factors=True,
    )
