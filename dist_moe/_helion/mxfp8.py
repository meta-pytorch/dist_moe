# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 wire publication and staged peer expert projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import torch
from helion.dist_moe.kernels import (
    helion_blockscaled_activation,
    helion_mxfp8_gathered,
)
from helion.dist_moe.kernels import (
    helion_mxfp8_batched as mx,
)

from . import Gate, config_gate, launch
from .blockscaled import may_use_checked_mxfp8_gate

if TYPE_CHECKING:
    from .._blockscaled import _BlockscaledWeight
    from ..api import Config
    from .blockscaled import BlockRoutes


# The provider stores this DSL function's geometry-specific presets. Its
# untuned declaration keeps the peer mover on the projection's companion warps.
_gathered_w13 = helion.kernel(
    helion_mxfp8_gathered._mxfp8_gathered_gated_rows,
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    autotune_config_overrides={
        **mx._mxfp8_batched_gated_rows.settings.autotune_config_overrides,
        "cross_loop_pipeline": "companion",
    },
    config=helion.Config(cross_loop_pipeline="companion"),
)


def _record_factors(
    factors: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Keep the tables alive on each stream that reads them."""
    for table in factors:
        table.record_stream(torch.cuda.current_stream(table.device))
    return factors


def prepare_factors(
    config: Config, device: torch.device, world: int, capacity: int, *, real_peers: bool
) -> tuple[torch.Tensor, ...] | None:
    """Build only the BF16 lookup tables that an MXFP8 context can consume."""
    situ = config.activation == "situ_glu"
    if not situ and not (
        config.inference
        and real_peers
        and may_use_checked_mxfp8_gate(
            world,
            config.max_num_local_input_tokens,
            config.top_k,
            config.num_experts // world,
            config.hidden_dim,
            capacity,
        )
    ):
        return None

    # The kernels index both forward factors and backward slopes by BF16 bits.
    domain = (
        torch.arange(65536, dtype=torch.int32, device=device)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    shape = (65536,) if config.inference else (65536, 2)
    gate = torch.empty(shape, dtype=torch.float32, device=device)
    options = config_gate(config)
    factors: tuple[torch.Tensor, ...]
    if not situ:
        launch(
            helion_blockscaled_activation._fill_swiglu_bf16_gate,
            domain,
            gate,
            *options[:3],
        )
        factors = (gate,)
    elif config.inference:
        up = torch.empty_like(gate)
        launch(
            helion_blockscaled_activation._fill_situ_bf16_factors,
            domain,
            gate,
            up,
            *options[4:],
        )
        factors = (gate, up)
    else:
        from helion.dist_moe.kernels import helion_mxfp8_batched_training

        up, slope = torch.empty_like(gate), torch.empty_like(gate)
        launch(
            helion_mxfp8_batched_training.fill_gate_factors,
            domain,
            gate,
            *options,
            up,
            slope,
        )
        factors = (gate, up, slope)
    torch.cuda.current_stream(device).synchronize()
    return factors


def publish(
    x_TD: torch.Tensor,
    wire_TB: torch.Tensor,
    ids_TK: torch.Tensor,
    routing_TK: torch.Tensor,
    token_count_1: torch.Tensor,
    peer_routes: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Publish E4M3 payload, natural E8M0 row scales, routed IDs and token count."""
    dim = x_TD.size(1)
    launch(
        mx._quant_mx_route_words,
        x_TD.contiguous().view(torch.int32).unflatten(1, (-1, 4, 4)),
        wire_TB[:, :dim].view(torch.int32).unflatten(1, (-1, 4, 2)),
        wire_TB[:, dim : dim + dim // 32],
        ids_TK,
        routing_TK,
        token_count_1,
        *(peer_routes or ()),
    )


def experts(
    w13: _BlockscaledWeight,
    w2: _BlockscaledWeight,
    routes: BlockRoutes,
    dest0_SD: torch.Tensor,
    dest1_SD: torch.Tensor,
    gate: Gate,
    *,
    interleaved_fc13: bool,
    factors: tuple[torch.Tensor, ...] | None,
) -> None:
    """Read or gather the expert slab, then run W13, its gate, and W2 into both peer windows."""
    e, rows = routes.route_codes.shape
    _, d, f = w2.w_q_fprop.shape
    total = e * rows
    payload, scales = d // 4, d // 128
    gather_M, atom_rows_A, offsets_E1 = (
        routes.fwd_gather_ptrs,
        routes.atom_rows,
        routes.expert_offsets,
    )
    w13_q_EFD, w13_scales_ES = w13.w_q_fprop, w13.w_scale_fprop.view(e, -1)
    w2_q_EDF, w2_scales_ES = w2.w_q_fprop, w2.w_scale_fprop.view(e, -1)
    if interleaved_fc13 and dest0_SD.size(0) >= 64 * 256:
        template = atom_rows_A.new_empty(payload + scales)
        input_scales_S = atom_rows_A.new_empty(total * scales)
        launch(
            helion_mxfp8_gathered.gather_peer_scale_atoms,
            input_scales_S,
            template,
            gather_M,
            atom_rows_A,
            payload,
            scales,
        )
        h2_q_EMF, h2_scales_ES = launch(
            _gathered_w13,
            atom_rows_A.new_empty((e, rows, d), dtype=torch.float8_e4m3fn),
            w13_q_EFD,
            input_scales_S.view(torch.uint8).view(e, -1),
            w13_scales_ES,
            offsets_E1,
            gather_M,
            template[:payload],
            *gate,
        )
    else:
        data = routes.packed_input
        if data is None:
            data = atom_rows_A.new_empty(total * (payload + scales))
            launch(
                mx.gather_peer_atoms,
                data,
                data[: payload + scales],
                gather_M,
                atom_rows_A,
                total,
                payload,
                scales,
            )
        a, s = data.split((total * payload, total * scales))
        x_q_EMD = a.view(torch.float8_e4m3fn).view(e, rows, d)
        input_scales_ES = s.view(torch.uint8).view(e, -1)
        h2_q_EMF = atom_rows_A.new_empty((e, rows, f), dtype=torch.float8_e4m3fn)
        h2_scales_ES = atom_rows_A.new_empty((e, rows * (f // 32)), dtype=torch.uint8)
        if interleaved_fc13:
            operands = (
                x_q_EMD,
                w13_q_EFD,
                input_scales_ES,
                w13_scales_ES,
                h2_q_EMF,
                h2_scales_ES,
                offsets_E1,
            )
            # Checked routes can place the dense input themselves or use the normal gather.
            if factors is not None and len(factors) == 1 and routes.peer_copy is None:
                (gate_factor,) = _record_factors(factors)
                launch(
                    mx._mxfp8_batched_gate_table_rows,
                    *operands,
                    gate_factor,
                    gate[0],
                    gate[2],
                )
            elif factors is not None and len(factors) == 2:
                launch(
                    mx._mxfp8_batched_table_rows, *operands, *_record_factors(factors)
                )
            else:
                launch(mx._mxfp8_batched_gated_rows, *operands, *gate)
        else:
            h1_EM2F = dest0_SD.new_empty((e, rows, 2 * f))
            launch(
                mx._mxfp8_batched_rows,
                x_q_EMD,
                w13_q_EFD,
                input_scales_ES,
                w13_scales_ES,
                h1_EM2F,
                offsets_E1,
            )
            words = (
                h1_EM2F.view(torch.int32).view(total, 2, f // 32, 4, 4),
                h2_q_EMF.view(torch.int32).view(total, f // 32, 4, 2),
                h2_scales_ES.view(-1),
                atom_rows_A,
                gather_M,
            )
            if factors is None or len(factors) == 1:
                launch(mx._gate_quant_atoms, *words, *gate)
            else:
                launch(mx._gate_table_atoms, *words, *_record_factors(factors))
    launch(
        mx._mxfp8_batched_peer_rows,
        h2_q_EMF,
        w2_q_EDF,
        h2_scales_ES,
        w2_scales_ES,
        offsets_E1,
        routes.route_codes,
        routes.inverse_owners,
        dest0_SD,
        dest1_SD,
    )
