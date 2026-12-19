# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build expert-row placement tables for two-rank BF16 grouped projections."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal

import helion
import torch
import triton
from helion.dist_moe.kernels import (
    helion_bf16_gather_project,
    helion_grouped,
    helion_routing,
    helion_transport,
)

from .._buffers import (
    _ROUTING_HEADER_SIZE_BYTES,
    _routing_ids_view,
    _routing_token_count_view,
    is_fake_symmetric_memory,
)
from .._routing_metadata import DistDispatchRoutingOutput, _routing_ptrs_capacity
from ..kernels.triton.dist_dispatch_routing_kernel import (
    _triton_bf16_placement_from_scatter,
    _triton_check_bf16_rank_totals,
)
from . import launch as _launch

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel

    from .._buffers import SymmetricMemoryBuffer
    from ..api import Context


def routing_capacity(context: Context, ids_TK: torch.Tensor) -> int:
    """Bound the BF16 pointer tables by both the topology and the receive limit."""
    assert context.memory_plan is not None
    world = context.group.size()
    tokens, topk = ids_TK.shape
    return _routing_ptrs_capacity(
        world_size=world,
        num_tokens=tokens,
        topk=topk,
        num_local_experts=context.config.num_experts // world,
        m_multiple_of=0,
        max_num_recv_tokens=context.memory_plan.total_scratch_capacity_rows,
    )


def padded_projection_rows(capacity: int) -> int:
    """Return the MMA row span, including one tile when an empty route needs a template."""
    return 128 if capacity <= 128 else (capacity + 255) // 256 * 256


def supports_gather_projection(
    capacity: int, hidden_dim: int, arena_bf16_elements: int
) -> bool:
    """Require one producer tile per row and 32-bit arena indexing for the grouped worklist."""
    (gather_columns,) = helion_transport.peer_rows.configs[0].config["block_sizes"]
    return (
        capacity >= 64 * 256
        and hidden_dim <= gather_columns
        and arena_bf16_elements < 2**31
    )


@cache
def gather_projection(
    mode: Literal["inference_w13", "training_w13", "w2_dgrad"],
    *,
    situ: bool = False,
    rows: int = 1,
) -> Kernel:
    """Bind a fallback schedule for a projection that gathers its own input rows."""
    if mode == "inference_w13":
        project = helion_bf16_gather_project._gather_project_gated
        chunk = 2 if situ else 1
    else:
        assert not situ and rows == 1
        project = (
            helion_bf16_gather_project._gather_project_gated_arena
            if mode == "training_w13"
            else helion_bf16_gather_project._gather_project
        )
        chunk = 4
    gather = {
        **helion_transport.peer_rows.configs[0].config,
        "num_threads": [32],
        "cute_lane_unroll": 16,
        "cute_proven_bounds": True,
    }
    projection = {
        **helion_grouped._project_mma.configs[0].config,
        "tcgen05_grouped_worklist_orientation": "mn",
        "tcgen05_grouped_worklist_source_m_tile": 256,
        "tcgen05_grouped_worklist_mma_n": 224 if mode == "training_w13" else 256,
        "tcgen05_ab_stages": 7 if mode == "training_w13" else 6,
        # Helion 1.6.4 waits only for rows gathered for this expert.
        # Zero-fill the rest of the tile while the next expert is in flight.
        "tcgen05_grouped_full_allocation_a": False,
        "tcgen05_l2_swizzle_size": 32,
        "tcgen05_consumer_regs": 256,
        "cute_min_blocks_per_mp": 1,
    }
    if situ:
        # Two tanh evaluations per output need more epilogue lanes than SwiGLU.
        projection["tcgen05_epi_warp_groups"] = 2
    return helion.kernel(
        project,
        backend="cute",
        static_shapes=True,
        fast_math=False,
        cute_exact_division=mode != "w2_dgrad",
        config=helion.Config(
            cross_loop_pipeline="companion",
            cute_companion_warps=2,
            cute_companion_chunk=chunk,
            cute_companion_rows=rows,
            cute_companion_configs=[gather, projection],
        ),
    )


_placed = helion.kernel(
    helion_grouped._project_placed,
    backend="cute",
    static_shapes=True,
    config=helion.Config(
        **{
            **helion_grouped._project_mma.configs[0].config,
            "tcgen05_grouped_worklist_orientation": "mn",
            "tcgen05_grouped_worklist_source_m_tile": 128,
            "tcgen05_grouped_worklist_mma_n": 192,
            "tcgen05_ab_stages": 10,
            "cute_min_blocks_per_mp": 1,
        }
    ),
)


@dataclass(frozen=True)
class Bf16Placement:
    """Route code per local expert row and owning row per original rank/slot."""

    route_codes_EM: torch.Tensor
    owners_RS: torch.Tensor

    def project(
        self,
        rows_MK: torch.Tensor,
        weight_EDK: torch.Tensor,
        offsets_E1: torch.Tensor,
        destination: SymmetricMemoryBuffer,
    ) -> None:
        """Contract private expert rows directly into peer destinations in original slot order."""
        shape = (self.owners_RS.size(1), weight_EDK.size(1))
        dest0_SD = destination.hdl.get_buffer(0, shape, torch.bfloat16)
        dest1_SD = destination.hdl.get_buffer(1, shape, torch.bfloat16)
        _launch(
            _placed,
            rows_MK,
            weight_EDK,
            offsets_E1,
            self.route_codes_EM,
            self.owners_RS,
            dest0_SD,
            dest1_SD,
        )


def make_placement(
    context: Context,
    template: torch.Tensor,
    capacity: int,
    slots: int,
    experts: int,
    *,
    short_sorted: bool = False,
    reduction: int | None = None,
) -> Bf16Placement | None:
    """Allocate the two peer tables when the placed W2 worklist can use them."""
    if (
        context.group.size() != 2
        or is_fake_symmetric_memory(context.buffers.combine)
        or _placed.settings.index_dtype not in (None, torch.int32)
    ):
        return None
    if short_sorted:
        if context.config.hidden_dim != 256 or context.config.intermediate_dim != 256:
            return None
        slab = 256
    else:
        if 2 * slots <= 1024 or capacity < 256 * experts:
            return None
        slab = triton.cdiv(capacity, 256) * 256
    hidden = context.config.hidden_dim
    if reduction is None:
        reduction = context.config.intermediate_dim
    if (
        max(
            experts * slab,
            2 * slots,
            experts * hidden * reduction,
            slab * reduction,
            slots * hidden,
        )
        >= 2**31
    ):
        return None
    return Bf16Placement(
        template.new_empty((experts, slab), dtype=torch.int32),
        template.new_empty((2, slots), dtype=torch.int32),
    )


def staged_bf16_routes(
    context: Context,
    x_TD: torch.Tensor,
    ids_TK: torch.Tensor,
    *,
    save_for_backward: bool,
) -> tuple[DistDispatchRoutingOutput, torch.Tensor, Bf16Placement] | None:
    """Snapshot published BF16 routes, validate their layout, and assign each destination once."""
    world = context.group.size()
    tokens, topk = ids_TK.shape
    slots = tokens * topk
    experts = context.config.num_experts
    local = experts // world
    capacity = routing_capacity(context, ids_TK)
    placement = make_placement(context, x_TD, capacity, slots, local)
    if placement is None:
        return None
    buffers = context.buffers
    rank = context.group.rank()
    gather_ptrs_M = x_TD.new_empty(capacity, dtype=torch.int64)
    scatter_ptrs_M = torch.empty_like(gather_ptrs_M)
    grad_ptrs_M = torch.empty_like(gather_ptrs_M) if save_for_backward else None
    offsets_E1 = gather_ptrs_M.new_empty(local + 1)
    ids_RS, headers_match_1 = _launch(
        helion_routing.snapshot_checked,
        _routing_ids_view(buffers.routing, rank, (tokens, topk)).view(-1),
        _routing_token_count_view(buffers.routing, rank),
        buffers.routing.buffer_ptrs_tensor,
        tokens,
        _ROUTING_HEADER_SIZE_BYTES,
    )
    counts_CE = _launch(helion_routing.histogram, ids_RS, experts)
    prior_CE, totals_E = _launch(helion_routing.prefix_counts, counts_CE)
    # The public overflow diagnostic includes the actual receive rows. All
    # metadata above is rank-private and the compactor has not derived peer addresses.
    _triton_check_bf16_rank_totals[(1,)](
        totals_E, headers_match_1, rank, local, capacity, triton.next_power_of_2(local)
    )
    sizes_E, before_E, recv_R = _launch(
        helion_routing.rank_layout_bf16_checked,
        totals_E,
        offsets_E1,
        headers_match_1,
        2,
        rank,
        capacity,
    )
    stride = x_TD.size(1) * x_TD.element_size()
    _launch(
        helion_routing.compact,
        ids_RS,
        prior_CE,
        before_E,
        buffers.dispatch.buffer_ptrs_tensor,
        buffers.combine.buffer_ptrs_tensor,
        gather_ptrs_M,
        scatter_ptrs_M,
        grad_ptrs_M,
        rank,
        topk,
        stride,
        stride,
        stride,
        placement.route_codes_EM,
        placement.owners_RS,
    )
    return (
        DistDispatchRoutingOutput(
            sizes_E,
            recv_R,
            grad_ptrs_M if grad_ptrs_M is not None else gather_ptrs_M.new_empty(0),
            gather_ptrs_M,
            scatter_ptrs_M,
        ),
        offsets_E1,
        placement,
    )


def placement_from_saved_scatter(
    context: Context, scatter_ptrs_M: torch.Tensor, offsets_E1: torch.Tensor, slots: int
) -> Bf16Placement | None:
    """Reconstruct the typed destinations solely from explicit registered backward operands."""
    result = make_placement(
        context,
        scatter_ptrs_M,
        scatter_ptrs_M.numel(),
        slots,
        offsets_E1.numel() - 1,
        reduction=2 * context.config.intermediate_dim,
    )
    if result is None:
        return None
    slab = result.route_codes_EM.size(1)
    _triton_bf16_placement_from_scatter[
        (result.route_codes_EM.size(0), triton.cdiv(slab, 256))
    ](
        scatter_ptrs_M,
        offsets_E1,
        context.buffers.combine.buffer_ptrs_tensor,
        result.route_codes_EM,
        result.owners_RS,
        slots,
        context.hidden_dim * torch.bfloat16.itemsize,
        slab,
        256,
    )
    return result
