# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion forward expert computation on public Dist-MoE routing buffers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from helion.dist_moe.kernels import (
    helion_grouped,
    helion_transport,
)
from helion.dist_moe.kernels.helion_routing_bf16 import (
    bf16_peer_offsets_checked,
)

from .._buffers import (
    _ROUTING_HEADER_SIZE_BYTES,
    _initialize_fake_peer_scatter_output,
    is_fake_symmetric_memory,
)
from .._routing_metadata import (
    DistDispatchRoutingOutput,
    _check_bounded_bf16_routes,
    dist_dispatch_routing,
)
from .._triton_ops import swiglu_fwd
from ..kernels.triton.checked_expert_routing import _checked_direct_expert_rows
from . import config_gate, launch
from .bf16_routing import (
    gather_projection,
    make_placement,
    padded_projection_rows,
    routing_capacity,
    staged_bf16_routes,
    supports_gather_projection,
)

if TYPE_CHECKING:
    from ..api import Context
    from .bf16_routing import Bf16Placement


def validate_device(device: torch.device) -> None:
    """Check the grouped TCGEN05 target before collective buffer allocation."""
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise ValueError("Helion BF16 grouped projections require SM100 or SM103")


def aligned_weight(weight_ENK: torch.Tensor) -> torch.Tensor:
    """Provide an aligned base and expert stride for a contiguous grouped TMA weight."""
    if weight_ENK.const_data_ptr() % 16:
        return weight_ENK.clone(memory_format=torch.contiguous_format)
    if weight_ENK.size(0) == 1 and weight_ENK.stride(0) != weight_ENK.numel():
        # PyTorch ignores singleton strides for contiguity. TMA encodes them.
        return weight_ENK.as_strided(
            weight_ENK.shape, (weight_ENK.numel(), weight_ENK.size(2), 1)
        )
    return weight_ENK


def _route(
    context: Context, x_TD: torch.Tensor, ids_TK: torch.Tensor, local_experts: int
) -> tuple[
    DistDispatchRoutingOutput, torch.Tensor, Bf16Placement | None, torch.Tensor | None
]:
    """Return checked peer pointers and offsets with any sorted input and W2 placement."""
    buffers = context.buffers
    world = context.group.size()
    tokens, topk = ids_TK.shape
    experts = context.config.num_experts
    assert context.memory_plan is not None
    limit = context.memory_plan.total_scratch_capacity_rows
    lanes = world * tokens * topk
    block = 1 << (lanes - 1).bit_length()
    bits = block.bit_length()
    # This CTA scans a packed 63-bit word of local expert counts. A wider
    # layout uses the regular routing path before the Helion projections.
    if (
        world <= 8
        and experts <= 32
        and local_experts <= 8
        and lanes <= 1024
        and bits * local_experts <= 63
    ):
        capacity = routing_capacity(context, ids_TK)
        sizes_E = x_TD.new_empty(local_experts, dtype=torch.int32)
        gather_ptrs_M = x_TD.new_empty(capacity, dtype=torch.int64)
        scatter_ptrs_M = torch.empty_like(gather_ptrs_M)
        offsets_E1 = x_TD.new_empty(local_experts + 1, dtype=torch.int64)
        received_R = x_TD.new_empty(world, dtype=torch.int32)
        routing = DistDispatchRoutingOutput(
            sizes_E, received_R, gather_ptrs_M[:0], gather_ptrs_M, scatter_ptrs_M
        )
        peer_words_W = None
        peer_address_1 = context._helion_activation_address_1
        if world == 2 and peer_address_1 is not None:
            assert context.activation_buffer is not None
            arena = context.activation_buffer.buffer
            reserved = context.memory_plan.inference_operand_bytes
            if reserved is not None and x_TD.nbytes <= reserved:
                # This inference call owns the scratch until the gather has consumed
                # the remote rows. Its address stays valid through graph replay.
                peer_words_W = arena[: x_TD.nbytes].view(torch.int64)
        if world == 2 and lanes > 0 and not is_fake_symmetric_memory(buffers.dispatch):
            # Check the receive limit before publishing either pointer table
            # or the optional destinations for the W2 projection.
            stride = x_TD.size(1) * x_TD.element_size()
            row_words = stride // 8
            # Up to four warps can sort the published rows while copying.
            copy_words = (
                min(256, 1 << (row_words - 1).bit_length()) if block <= 128 else 0
            )
            copy_slots = topk if copy_words and topk <= 4 else 1
            sorted_RD = None
            placement = None
            if copy_words:
                placement = make_placement(
                    context,
                    x_TD,
                    capacity,
                    tokens * topk,
                    local_experts,
                    short_sorted=True,
                )
                # W13 sizes its gated output from these rows. Placed W2 needs
                # the whole tile even when the router copies only a live prefix.
                rows = (
                    placement.route_codes_EM.size(1)
                    if placement
                    else padded_projection_rows(capacity)
                )
                sorted_RD = x_TD.new_empty((rows, x_TD.size(1)))
                copies = (lanes // copy_slots) * (
                    (row_words + copy_words - 1) // copy_words
                )
                peer_words_W = None
            else:
                copies = (
                    0
                    if peer_words_W is None
                    else (peer_words_W.numel() + block - 1) // block
                )
            _checked_direct_expert_rows[(1 + copies,)](
                buffers.routing.buffer_ptrs_tensor,
                buffers.dispatch.buffer_ptrs_tensor,
                buffers.combine.buffer_ptrs_tensor,
                sizes_E,
                received_R,
                offsets_E1,
                gather_ptrs_M,
                scatter_ptrs_M,
                placement.route_codes_EM if placement is not None else None,
                placement.owners_RS if placement is not None else None,
                None,
                context.group.rank(),
                tokens,
                topk,
                local_experts,
                _ROUTING_HEADER_SIZE_BYTES,
                stride,
                stride,
                capacity,
                placement.route_codes_EM.size(1) if placement is not None else 0,
                0,
                block,
                bits,
                lanes > capacity,
                "",
                PAD_ROWS=1,
                peer_words=peer_words_W,
                sorted_words=sorted_RD.view(torch.int64)
                if sorted_RD is not None
                else None,
                COPY_WORDS=copy_words or 128,
                COPY_SLOTS=copy_slots,
            )
            return routing, offsets_E1, placement, sorted_RD
        _check_bounded_bf16_routes(
            buffers.routing, tokens, topk, local_experts, capacity
        )
        launch(
            bf16_peer_offsets_checked,
            buffers.routing.buffer_ptrs_tensor,
            buffers.dispatch.buffer_ptrs_tensor,
            buffers.combine.buffer_ptrs_tensor,
            sizes_E,
            received_R,
            gather_ptrs_M,
            scatter_ptrs_M,
            offsets_E1,
            x_TD.new_empty(1, dtype=torch.bool),
            context.group.rank(),
            tokens,
            topk,
            x_TD.size(1) * x_TD.element_size(),
            _ROUTING_HEADER_SIZE_BYTES,
            capacity,
            block,
            peer_words_W,
            peer_address_1 if peer_words_W is not None else None,
        )
        return routing, offsets_E1, None, None

    staged = staged_bf16_routes(context, x_TD, ids_TK, save_for_backward=False)
    if staged is not None:
        return (*staged, None)
    routing = dist_dispatch_routing(
        tokens=x_TD,
        expert_ids=ids_TK,
        num_experts=experts,
        group=context.group,
        comm_buffer=buffers,
        generate_bwd_gather_ptrs=False,
        use_low_latency=True,
        max_num_recv_tokens=limit,
    )
    offsets_E1 = launch(
        helion_transport.expert_offsets, routing.num_tokens_per_local_experts, None
    )
    return routing, offsets_E1, None, None


def expert_rows(
    context: Context,
    x_TD: torch.Tensor,
    ids_TK: torch.Tensor,
    w13_EFD: torch.Tensor,
    w2_EDF: torch.Tensor,
) -> torch.Tensor:
    """Gather peer rows, project W13 and W2, and scatter into the combine buffer.

    Args:
        context: Context whose symmetric inputs have been published on all ranks.
        x_TD: Local published BF16 input rows.
        ids_TK: Local published top-k IDs.
        w13_EFD: Contiguous BF16 gate/up weights in ordinary row order.
        w2_EDF: Contiguous BF16 down-projection weights.

    Returns:
        Local BF16 route rows. The caller synchronizes peers before reading them.
    """
    config = context.config
    routing, offsets_E1, placement, gathered_RD = _route(
        context, x_TD, ids_TK, w13_EFD.shape[0]
    )
    capacity = routing.fwd_gather_ptrs.numel()
    short_pair = (
        context.group.size() == 2
        and w13_EFD.size(0) <= 8
        and 2 * ids_TK.numel() <= 1024
    )
    # The GEMM operates on full physical MMA tiles. Only live pointers belong
    # to this rank, so the transfers use the original table capacity.
    padded_rows = padded_projection_rows(capacity)
    rows_RD = (
        gathered_RD
        if gathered_RD is not None
        else w13_EFD.new_empty((padded_rows, config.hidden_dim))
    )
    gate = config_gate(config)
    clamped, alpha, limit, situ, gate_beta, up_beta = gate
    # At 64 row tiles the companion warps can feed the grouped projection
    # while its tensor cores work on earlier rows.
    assert context.activation_buffer is not None
    arena = context.activation_buffer.buffer
    if placement is not None and supports_gather_projection(
        capacity, config.hidden_dim, arena.nbytes // torch.bfloat16.itemsize
    ):
        companion_rows = 2 if situ and capacity % 2 == 0 else 1
        gated_RF = launch(
            gather_projection("inference_w13", situ=situ, rows=companion_rows),
            rows_RD,
            rows_RD[0],
            routing.fwd_gather_ptrs,
            offsets_E1,
            arena.view(torch.bfloat16),
            offsets_E1[:1],
            w13_EFD,
            capacity,
            False,
            *gate,
            True,
        )
    else:
        if gathered_RD is None:
            launch(
                helion_transport.peer_rows,
                rows_RD[:capacity],
                rows_RD[0],
                routing.fwd_gather_ptrs,
                offsets_E1,
                False,
            )
        if placement is None and (padded_rows < 256 or short_pair):
            rank = context.group.rank()
            num_recv_rows_1 = routing.num_tokens_per_rank[rank : rank + 1]
            projected_RF = launch(
                helion_grouped._project_mma_decode,
                rows_RD,
                w13_EFD,
                offsets_E1,
            )
            # W13 owns its result, and the gather input has no later readers.
            # A flat prefix keeps W2's rows contiguous when F is smaller than D.
            if config.intermediate_dim <= config.hidden_dim:
                gated_RF = rows_RD.view(-1)[
                    : padded_rows * config.intermediate_dim
                ].view(padded_rows, config.intermediate_dim)
            else:
                gated_RF = rows_RD.new_empty((padded_rows, config.intermediate_dim))
            swiglu_fwd(
                projected_RF[:capacity],
                z=gated_RF[:capacity],
                num_recv_tokens=num_recv_rows_1,
                clamped=clamped,
                alpha=alpha,
                limit=limit,
                situ_glu=situ,
                situ_glu_gate_beta=gate_beta,
                situ_glu_up_beta=up_beta,
            )
        else:
            gated_RF = launch(
                helion_grouped._project_gated_mma,
                rows_RD,
                w13_EFD,
                offsets_E1,
                *gate,
                True,
            )
    combine = context.buffers.combine
    _initialize_fake_peer_scatter_output(combine)
    if placement is not None:
        placement.project(gated_RF, w2_EDF, offsets_E1, combine)
    else:
        projected_RD = launch(
            helion_grouped._project_mma_decode, gated_RF, w2_EDF, offsets_E1
        )
        launch(
            helion_transport.peer_rows,
            projected_RD[:capacity],
            projected_RD[0],
            routing.scatter_ptrs,
            offsets_E1,
            True,
        )
    return combine.local().view(-1, config.hidden_dim)
