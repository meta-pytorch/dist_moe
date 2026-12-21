# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion NVFP4 G8 inference over staged Dist-MoE routing buffers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from helion.dist_moe.kernels import helion_nvfp4_g8 as g8
from helion.dist_moe.kernels import helion_nvfp4_wire

from . import Gate, launch

if TYPE_CHECKING:
    from .._blockscaled import _BlockscaledWeight
    from .blockscaled import BlockRoutes


def _lane_groups(rows: int) -> int:
    """Use two 16-value groups per lane when a long row encoder can pair them."""
    # NVFP4 widths are multiples of 256, so 16-value groups always pair.
    return 2 if rows >= 1024 else 1


def publish(
    x_TD: torch.Tensor,
    wire_TB: torch.Tensor,
    ids_TK: torch.Tensor,
    routing_TK: torch.Tensor,
    token_count_1: torch.Tensor,
    peer_routes: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Publish packed input, group scales, row inverse, IDs and token count together."""
    tokens, hidden = x_TD.shape
    payload = hidden // 2
    scales = hidden // 16
    end = payload + scales
    if wire_TB.shape != (tokens, (end + 4 + 15) // 16 * 16):
        raise ValueError(
            "NVFP4 wire rows must hold aligned payload, scales and row inverse"
        )
    launch(
        helion_nvfp4_wire._quant_nv_routes_into_wire,
        x_TD.view(torch.int32).unflatten(1, (-1, 8)),
        x_TD.const_data_ptr(),
        wire_TB[:, :payload].view(torch.int32).unflatten(1, (-1, 2)),
        wire_TB[:, payload:end],
        wire_TB[:, end : end + 4].view(torch.float32)[:, 0],
        ids_TK,
        routing_TK,
        token_count_1,
        _lane_groups(tokens),
        *(peer_routes or ()),
    )


def _rhs(weight: _BlockscaledWeight) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """View native prepared FP4 bytes and scales in the batched contraction layout."""
    packed = weight.w_q_fprop
    experts, width, bytes_per_row = packed.shape
    inverse = weight.w_global_scale_inv
    if inverse is None or inverse.shape != (experts,):
        raise ValueError("Helion NVFP4 inference requires one inverse scale per expert")
    rhs = packed.view(experts, width, bytes_per_row // 8, 8).permute(0, 2, 3, 1)
    return rhs, weight.w_scale_fprop.view(experts, -1), inverse


def experts(
    w13: _BlockscaledWeight,
    w2: _BlockscaledWeight,
    routes: BlockRoutes,
    dest0_SD: torch.Tensor,
    dest1_SD: torch.Tensor,
    gate: Gate,
    *,
    interleaved_fc13: bool,
    factors: tuple[torch.Tensor, torch.Tensor] | None,
) -> None:
    """Gather NVFP4 operands, gate W13, requantize, and place W2 in both peers' slots.

    Args:
        w13: Native G8-interleaved W13 inference operand and signed scales.
        w2: Native down-projection inference operand and signed scales.
        routes: Checked expert offsets, peer addresses and per-slab row owners.
        dest0_SD: Rank zero's symmetric BF16 route rows.
        dest1_SD: Rank one's symmetric BF16 route rows.
        gate: Canonical activation switches and coefficients.
        interleaved_fc13: Layout witness supplied with the prepared W13 weight.
        factors: Optional SiTU tables used by the shared MXFP8 dispatcher.
    """
    clamped, alpha, limit, *_ = gate
    edges = routes.expert_offsets
    owners = routes.inverse_owners
    placements = routes.route_codes
    atoms = routes.atom_rows
    gather = routes.fwd_gather_ptrs
    experts, rows = placements.shape
    hidden = dest0_SD.shape[1]
    intermediate = w13.w_q_fprop.shape[1] // 2
    total = experts * rows
    payload, scales = hidden // 8, hidden // 64
    fields = payload + scales + 1
    storage = routes.packed_input
    if storage is None:
        storage = placements.new_empty(total * fields)
        launch(
            g8.gather_peer_row_fields,
            storage,
            storage[:fields],
            gather,
            edges,
            rows,
            payload,
            scales,
            True,
            0,
            atoms,
            False,
        )
    quant, scale, inverse = storage.split((total * payload, total * scales, total))
    quant = quant.view(torch.float4_e2m1fn_x2).view(experts, rows, hidden // 16, 8)
    scale = scale.view(torch.float8_e4m3fn).view(experts, -1)
    inverse = inverse.view(torch.float32).view(experts, rows)
    gated = dest0_SD.new_empty((experts, rows, intermediate))
    rhs, rhs_scale, rhs_inverse = _rhs(w13)
    launch(
        g8._nvfp4_g8_batched_gate,
        quant,
        rhs,
        scale,
        rhs_scale,
        gated,
        inverse,
        rhs_inverse,
        edges,
        alpha if clamped else None,
        limit if clamped else None,
    )

    groups = intermediate // 16
    payload_out = gated.new_empty((experts, rows, intermediate // 2), dtype=torch.uint8)
    scales_out = gated.new_empty((experts, rows * groups), dtype=torch.uint8)
    inverse_out = gated.new_empty((experts, rows), dtype=torch.float32)
    launch(
        g8._requant_g8_peer_prefix,
        gated.view(torch.int32).view(total, groups, 8),
        gated.data_ptr(),
        payload_out.view(torch.int32).view(total, groups, 2),
        scales_out.view(-1),
        inverse_out.view(-1),
        edges,
        atoms,
        _lane_groups(atoms.numel() * 128),
    )
    rhs, rhs_scale, rhs_inverse = _rhs(w2)
    launch(
        g8._nvfp4_batched_peer_rows,
        payload_out.view(torch.float4_e2m1fn_x2).view(experts, rows, groups, 8),
        rhs,
        scales_out.view(torch.float8_e4m3fn),
        rhs_scale,
        inverse_out,
        rhs_inverse,
        edges,
        placements,
        owners,
        dest0_SD,
        dest1_SD,
    )
