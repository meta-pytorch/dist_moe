# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BF16 expert projections and gradients on the public activation-slot layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import torch
from helion.dist_moe import grouped_bf16_gemm
from helion.dist_moe.kernels import (
    helion_bf16_peer_words,
    helion_grouped,
    helion_routing_checked,
    helion_swiglu,
    helion_transport,
)

from .._buffers import _ROUTING_HEADER_SIZE_BYTES
from .._routing_metadata import (
    DistDispatchRoutingOutput,
    _check_bounded_bf16_routes,
)
from . import config_gate
from . import launch as _launch
from .bf16_routing import (
    gather_projection,
    padded_projection_rows,
    routing_capacity,
    staged_bf16_routes,
    supports_gather_projection,
)

if TYPE_CHECKING:
    from .._activation_buffer import BackwardPlan, ForwardPlan
    from .._buffers import SymmetricMemoryBuffer
    from ..api import Config, Context
    from .bf16_routing import Bf16Placement


_arena_wgrad = helion.kernel(
    helion_grouped._weight_gradient_rows_arena,
    backend="cute",
    static_shapes=True,
    config=helion.Config(
        block_sizes=[256, 256, 64],
        cute_ragged_k_gemm=True,
        cute_ragged_k_stages=5,
        cute_ragged_k_store_rows=64,
    ),
)


def uses_packed_routes(world: int, slots: int, local_experts: int) -> bool:
    """Check that one CTA covers all peer slots and its expert prefix digits fit."""
    rows = world * slots
    return (
        world <= 2
        and rows <= 1024
        and local_experts <= 8
        and rows.bit_length() * local_experts <= 63
    )


def training_routes(
    context: Context, x_TD: torch.Tensor, ids_TK: torch.Tensor, save: bool
) -> (
    tuple[DistDispatchRoutingOutput, torch.Tensor, torch.Tensor, Bf16Placement | None]
    | None
):
    """Build the real routing tensors, local count and optional two-rank placement."""
    tokens, topk = ids_TK.shape
    world = context.group.size()
    local_experts = context.config.num_experts // world
    rows = world * tokens * topk
    digit_bits = rows.bit_length()
    if not uses_packed_routes(world, tokens * topk, local_experts):
        staged = staged_bf16_routes(context, x_TD, ids_TK, save_for_backward=save)
        if staged is None:
            return None
        routing, offsets_E1, placement = staged
        rank = context.group.rank()
        local_count_1 = routing.num_tokens_per_rank[rank : rank + 1]
        return (
            routing,
            offsets_E1,
            local_count_1.clone() if save else local_count_1,
            placement,
        )
    capacity = routing_capacity(context, ids_TK)
    counts_E = x_TD.new_empty(local_experts, dtype=torch.int32)
    rank_counts_R = counts_E.new_empty(world)
    local_count_1 = counts_E.new_empty(1)
    gather_ptrs_M = x_TD.new_empty(capacity, dtype=torch.int64)
    grad_ptrs_M = torch.empty_like(gather_ptrs_M) if save else None
    scatter_ptrs_M = torch.empty_like(gather_ptrs_M)
    offsets_E1 = gather_ptrs_M.new_empty(local_experts + 1)
    row_bytes = x_TD.size(1) * x_TD.element_size()
    buffers = context.buffers
    _check_bounded_bf16_routes(buffers.routing, tokens, topk, local_experts, capacity)
    _launch(
        helion_routing_checked.checked_peer_pack_routes,
        buffers.routing.buffer_ptrs_tensor,
        buffers.dispatch.buffer_ptrs_tensor,
        buffers.combine.buffer_ptrs_tensor,
        counts_E,
        rank_counts_R,
        gather_ptrs_M,
        scatter_ptrs_M,
        x_TD.new_empty(1, dtype=torch.bool),
        context.group.rank(),
        tokens,
        topk,
        1,
        row_bytes,
        row_bytes,
        _ROUTING_HEADER_SIZE_BYTES,
        capacity,
        1 << (max(32, rows) - 1).bit_length(),
        digit_bits,
        grad_ptrs_M,
        row_bytes if save else 0,
        None,
        None,
        0,
        None,
        offsets_E1,
        local_count_1,
    )
    return (
        DistDispatchRoutingOutput(
            counts_E,
            rank_counts_R,
            grad_ptrs_M if grad_ptrs_M is not None else gather_ptrs_M.new_empty(0),
            gather_ptrs_M,
            scatter_ptrs_M,
        ),
        offsets_E1,
        local_count_1,
        None,
    )


class TrainingExperts:
    """Run one forward or backward on private MMA rows and device-planned fields."""

    def __init__(
        self,
        config: Config,
        activation_buffer: torch.Tensor,
        counts_E: torch.Tensor,
        count_1: torch.Tensor,
        capacity: int,
        need_recompute_1: torch.Tensor | None = None,
        forward_offsets_E1: torch.Tensor | None = None,
        *,
        packed_rows: bool = False,
    ) -> None:
        """Bind the counts and addresses for this call without reading device data."""
        self.arena = activation_buffer.view(torch.bfloat16)
        self.count_1 = count_1
        self.capacity = capacity
        self.packed_rows = packed_rows
        self.padded_rows = padded_projection_rows(capacity) if capacity else 0
        # A pair of gather warps shares the tensor-core CTA. At least 64
        # row tiles keep both phases occupied on the measured two-rank route.
        self.gather_in_projection = (
            config.num_experts == 2 * counts_E.numel()
            and supports_gather_projection(
                capacity, config.hidden_dim, self.arena.numel()
            )
        )
        self.gate = config_gate(config)
        self.need_recompute_1 = need_recompute_1
        if need_recompute_1 is None:
            self.offsets_E1 = (
                forward_offsets_E1
                if forward_offsets_E1 is not None
                else _launch(helion_transport.expert_offsets, counts_E, None)
            )
            self.replay_offsets_E1 = self.offsets_E1
        else:
            self.offsets_E1, self.replay_offsets_E1 = _launch(
                helion_transport.training_expert_offsets,
                counts_E,
                need_recompute_1,
                None,
            )

    def _rows(self, width: int) -> torch.Tensor:
        """Allocate a physical MMA tile span while transports use only logical capacity."""
        return self.arena.new_empty((self.padded_rows, width))

    def _gather(
        self,
        ptrs_M: torch.Tensor,
        width: int,
        field_offset_1: torch.Tensor | None,
        offsets_E1: torch.Tensor,
    ) -> torch.Tensor:
        """Gather live rows and save them at their planner-selected byte offset."""
        rows_MC = self._rows(width)
        live_MC = rows_MC[: self.capacity]
        if field_offset_1 is None:
            if self.packed_rows:
                _launch(
                    helion_bf16_peer_words._gather_words,
                    live_MC.view(torch.int64),
                    live_MC[0].view(torch.int64),
                    live_MC[0].view(torch.int16),
                    ptrs_M,
                    offsets_E1,
                )
            else:
                _launch(
                    helion_transport.peer_rows,
                    live_MC,
                    live_MC[0],
                    ptrs_M,
                    offsets_E1,
                    False,
                )
        elif self.packed_rows and self.need_recompute_1 is None:
            _launch(
                helion_bf16_peer_words._gather_save_words,
                live_MC.view(torch.int64),
                live_MC[0].view(torch.int64),
                live_MC[0].view(torch.int16),
                ptrs_M,
                offsets_E1,
                self.arena.view(torch.int64),
                self.arena.view(torch.int16),
                field_offset_1,
            )
        else:
            _launch(
                helion_transport.peer_gather_save,
                live_MC,
                live_MC[0],
                ptrs_M,
                offsets_E1,
                self.arena,
                field_offset_1,
            )
        return rows_MC

    def _project(
        self, rows_MK: torch.Tensor, weight_ENK: torch.Tensor, offsets_E1: torch.Tensor
    ) -> torch.Tensor:
        """Contract live expert rows, supporting both forward and transposed DGRAD weights."""
        out_MN = self._rows(weight_ENK.size(1))
        return grouped_bf16_gemm(rows_MK, weight_ENK, offsets_E1, out=out_MN)

    def _scatter(
        self, rows_MC: torch.Tensor, ptrs_M: torch.Tensor, offsets_E1: torch.Tensor
    ) -> None:
        """Write each live expert row to the rank and route named by its peer pointer."""
        if self.packed_rows and offsets_E1 is self.offsets_E1:
            live_MC = rows_MC[: self.capacity]
            _launch(
                helion_bf16_peer_words._scatter_words,
                live_MC.view(torch.int64),
                live_MC[0].view(torch.int64),
                live_MC[0].view(torch.int16),
                ptrs_M,
                offsets_E1,
            )
            return
        _launch(
            helion_transport.peer_rows,
            rows_MC[: self.capacity],
            rows_MC[0],
            ptrs_M,
            offsets_E1,
            True,
        )

    def forward(
        self,
        w13_EFD: torch.Tensor,
        w2_EDF: torch.Tensor,
        gather_ptrs_M: torch.Tensor,
        scatter_ptrs_M: torch.Tensor,
        plan: ForwardPlan | BackwardPlan,
        arena_address_1: torch.Tensor | None = None,
        placement: Bf16Placement | None = None,
        destination: SymmetricMemoryBuffer | None = None,
        renew_h2_at_gradient: bool = False,
    ) -> None:
        """Publish W13, activate and scatter W2, conditionally repeating both GEMMs on replay."""
        if not self.capacity:
            return
        offsets_E1 = self.replay_offsets_E1
        if (
            self.need_recompute_1 is None
            and placement is not None
            and self.gather_in_projection
            and self.padded_rows * w13_EFD.size(1) <= self.arena.numel()
        ):
            assert destination is not None
            gathered_MD = self._rows(w13_EFD.size(2))
            h2_MF = _launch(
                gather_projection("training_w13"),
                gathered_MD,
                gathered_MD[0],
                gather_ptrs_M,
                offsets_E1,
                self.arena,
                plan.x_gathered_offset,
                plan.h1_offset,
                w13_EFD,
                self.capacity,
                *self.gate,
                True,
            )
            placement.project(h2_MF, w2_EDF, offsets_E1, destination)
            return
        gathered_MD = self._gather(
            gather_ptrs_M, w13_EFD.size(2), plan.x_gathered_offset, offsets_E1
        )
        h1_M2F = self._project(gathered_MD, w13_EFD, offsets_E1)
        h2_MF = self._rows(w2_EDF.size(2))
        if self.need_recompute_1 is None:
            assert arena_address_1 is not None
            _launch(
                helion_swiglu._private_gate_and_publish,
                arena_address_1,
                plan.h1_offset,
                None,
                self.count_1,
                None,
                h2_MF[: self.capacity],
                h1_M2F[: self.capacity],
                h1_M2F[0],
                None,
                self.capacity,
                *self.gate,
            )
        else:
            # Recompute writes H1 into scratch. A retained slot supplies its saved
            # H1 instead. Both epochs repopulate the planned H2 consumed by W2 WGRAD.
            _launch(
                helion_swiglu._replay_gate_and_publish,
                self.arena.data_ptr(),
                h1_M2F.data_ptr(),
                h2_MF.data_ptr(),
                plan.h1_offset,
                plan.h2_offset,
                self.count_1,
                self.need_recompute_1,
                h1_M2F[0],
                h2_MF[0],
                self.capacity,
                h2_MF.size(1),
                True,
                not renew_h2_at_gradient,
                *self.gate,
            )
        if placement is not None:
            assert destination is not None
            placement.project(h2_MF, w2_EDF, offsets_E1, destination)
        else:
            projected_MD = self._project(h2_MF, w2_EDF, offsets_E1)
            self._scatter(projected_MD, scatter_ptrs_M, offsets_E1)

    def w2_dgrad(
        self,
        w2_EDF: torch.Tensor,
        gather_ptrs_M: torch.Tensor,
        plan: BackwardPlan,
        publish_rows: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather peer output gradients for W2 WGRAD and return their activation derivative."""
        if not self.capacity:
            return self._rows(w2_EDF.size(1)), self._rows(w2_EDF.size(2))
        if self.gather_in_projection and not publish_rows:
            grad_h3_MD = self._rows(w2_EDF.size(1))
            grad_h2_MF = _launch(
                gather_projection("w2_dgrad"),
                grad_h3_MD,
                grad_h3_MD[0],
                gather_ptrs_M,
                self.offsets_E1,
                self.arena,
                plan.grad_h3_gathered_offset,
                w2_EDF.transpose(1, 2),
                self.capacity,
                False,
            )
            return grad_h3_MD, grad_h2_MF
        grad_h3_MD = self._gather(
            gather_ptrs_M,
            w2_EDF.size(1),
            plan.grad_h3_gathered_offset if publish_rows else None,
            self.offsets_E1,
        )
        grad_h2_MF = self._project(grad_h3_MD, w2_EDF.transpose(1, 2), self.offsets_E1)
        return grad_h3_MD, grad_h2_MF

    def w13_dgrad(
        self,
        w13_EFD: torch.Tensor,
        grad_h2_MF: torch.Tensor,
        scatter_ptrs_M: torch.Tensor,
        plan: BackwardPlan,
        publish_gradients: bool,
        renew_h2: bool,
        placement: Bf16Placement | None = None,
        destination: SymmetricMemoryBuffer | None = None,
    ) -> torch.Tensor:
        """Differentiate the saved gate pair, publish its planner rows and scatter route gradients."""
        grad_h1_M2F = self._rows(w13_EFD.size(1))
        if self.capacity:
            _launch(
                helion_swiglu._publish_gate_gradients,
                self.arena.data_ptr(),
                plan.h1_offset,
                plan.grad_h1_offset if publish_gradients else None,
                plan.grad_h2_offset if publish_gradients else None,
                plan.h2_offset if renew_h2 else None,
                self.count_1,
                grad_h2_MF[: self.capacity],
                grad_h1_M2F[: self.capacity].view(self.capacity, 2, -1),
                grad_h1_M2F[0],
                grad_h2_MF[0] if publish_gradients else None,
                grad_h2_MF[0] if renew_h2 else None,
                self.capacity,
                *self.gate,
            )
            if placement is not None:
                assert destination is not None
                placement.project(
                    grad_h1_M2F, w13_EFD.transpose(1, 2), self.offsets_E1, destination
                )
            else:
                grad_x_MD = self._project(
                    grad_h1_M2F, w13_EFD.transpose(1, 2), self.offsets_E1
                )
                self._scatter(grad_x_MD, scatter_ptrs_M, self.offsets_E1)
        return grad_h1_M2F

    def supports_weight_gradient(
        self, dest_ENK: torch.Tensor, accumulate: bool
    ) -> bool:
        """Check the layout and row-index limits of the overwrite-only BF16 kernel."""
        _, outputs, inputs = dest_ENK.shape
        # An empty route bypasses the kernel. A nonempty ragged-K gradient
        # needs at least two rows and 32-bit indexing for the whole BF16 arena.
        return (
            not accumulate
            and self.capacity != 1
            and dest_ENK.dtype == torch.bfloat16
            # A singleton expert dimension can be contiguous at any group
            # stride, but the ragged-K lowering requires this exact layout.
            and dest_ENK.stride() == (outputs * inputs, inputs, 1)
            and dest_ENK.data_ptr() % 16 == 0
            and outputs % 256 == 0
            and inputs % 256 == 0
            and self.capacity * inputs <= self.arena.numel()
            and max(self.capacity * outputs, dest_ENK.numel(), self.arena.numel())
            < 2**31
        )

    def weight_gradient(
        self,
        grad_rows_MN: torch.Tensor,
        field_offset_1: torch.Tensor,
        dest_ENK: torch.Tensor,
    ) -> None:
        """Overwrite the BF16 expert planes from the private DGRAD rows and planner inputs."""
        if self.capacity:
            _launch(
                _arena_wgrad,
                grad_rows_MN[: self.capacity],
                self.arena,
                field_offset_1,
                self.offsets_E1,
                dest_ENK,
            )
        else:
            dest_ENK.zero_()
