# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 expert projections using the public training planner's saved fields."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from helion.dist_moe.kernels import helion_mxfp8_batched as mx
from helion.dist_moe.kernels import (
    helion_mxfp8_batched_training as kernels,
)

from ..kernels.activation_buffer import (
    ACTIVATION_B_Q_OFFSET,
    ACTIVATION_B_SCALE_OFFSET,
    ACTIVATION_C_OFFSET,
    ACTIVATION_COL_Q_OFFSET,
    ACTIVATION_COL_SCALE_OFFSET,
    ACTIVATION_SOURCE_Y_OFFSET,
)
from . import Gate, conditional_replay, launch
from .blockscaled import peer_outputs

if TYPE_CHECKING:
    from .._blockscaled import _BlockscaledWeight
    from .._buffers import SymmetricMemoryBuffer


def prepare_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 32×32 BF16 tiles once for both weight orientations."""
    from helion.dist_moe.kernels.helion_mxfp8_weight_tiles import (
        _warp_tiles,
    )

    src = (
        w
        if w.is_contiguous()
        and w.storage_offset() % 4 == 0
        and w.const_data_ptr() % 8 == 0
        else w.clone(memory_format=torch.contiguous_format)
    )
    e, rows, width = src.shape
    quantized_ENK = torch.empty_like(src, dtype=torch.float8_e4m3fn)
    forward_scales_RS = src.new_empty((e * rows, width // 32), dtype=torch.uint8)
    backward_scales_RS = src.new_empty((e * width, rows // 32), dtype=torch.uint8)
    launch(_warp_tiles, src, quantized_ENK, forward_scales_RS, backward_scales_RS)
    return (
        quantized_ENK,
        forward_scales_RS.view(torch.float8_e8m0fnu),
        backward_scales_RS.view(torch.float8_e8m0fnu),
    )


def _offset(plan: torch.Tensor, index: int) -> torch.Tensor:
    """Preserve a graph-visible one-element view of a planner byte offset."""
    return plan.narrow(0, index, 1)


@dataclass(frozen=True)
class Experts:
    """One invocation's stable route placement and device-planned activation arena."""

    counts: torch.Tensor
    edges: torch.Tensor
    codes: torch.Tensor
    owners: torch.Tensor
    arena: torch.Tensor
    capacity: int
    world: int
    gate: Gate
    factors: tuple[torch.Tensor, ...] | None
    wgrad_stream: torch.cuda.Stream | None = None

    def _operand(self, height: int, depth: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate an E4M3 matrix per expert and its 128-row blocked scale atoms."""
        e = self.codes.size(0)
        quantized_ENK = self.counts.new_empty(
            (e, height, depth), dtype=torch.float8_e4m3fn
        )
        scales = quantized_ENK.new_empty((e, height * depth // 32), dtype=torch.uint8)
        return quantized_ENK, scales

    @property
    def live(self) -> int:
        """Maximum total padded rows a planner-backed quantizer may visit."""
        return min(self.codes.numel(), self.capacity)

    def _workers(self, dim: int) -> int:
        """Limit a packet gather to four resident blocks per SM."""
        sms = torch.cuda.get_device_properties(self.counts.device).multi_processor_count
        return max(1, min(self.live // 32 * (dim // 128), 4 * sms))

    def _table_args(self, backward: bool = False) -> tuple[torch.Tensor, ...]:
        """Keep the immutable SiTU factors alive on this consumer stream."""
        if self.factors is None:
            return ()
        gate, up, slope = self.factors
        tables = (slope if backward else gate, up)
        for table in tables:
            table.record_stream(torch.cuda.current_stream(table.device))
        return tuple(table.view(torch.int64).flatten() for table in tables)

    def forward(
        self,
        w13: _BlockscaledWeight,
        w2: _BlockscaledWeight,
        gather: torch.Tensor,
        combine: SymmetricMemoryBuffer,
        plan13: torch.Tensor,
        plan2: torch.Tensor,
        *,
        atom_rows: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather BF16 rows, save both column operands and H1 when needed, and scatter W2."""
        # The IF node owns a temporary CUDA stream. Register persistent factors
        # on its parent, which orders all child work and survives graph teardown.
        tables = self._table_args() if atom_rows is None else ()
        with conditional_replay(condition) as captured:
            counts, edges = self.counts, self.edges
            if condition is not None and not captured:
                active_1 = condition != 0
                counts = torch.where(active_1, counts, 0)
                edges = torch.where(active_1, edges, 0)
            self._forward(
                w13,
                w2,
                gather,
                combine,
                plan13,
                plan2,
                atom_rows,
                counts,
                edges,
                tables,
            )
        return combine.local()

    def _forward(
        self,
        w13: _BlockscaledWeight,
        w2: _BlockscaledWeight,
        gather: torch.Tensor,
        combine: SymmetricMemoryBuffer,
        plan13: torch.Tensor,
        plan2: torch.Tensor,
        atom_rows: torch.Tensor | None,
        counts: torch.Tensor,
        edges: torch.Tensor,
        tables: tuple[torch.Tensor, ...],
    ) -> None:
        """Launch the two projections inside the selected forward or recompute branch."""
        e, rows = self.codes.shape
        d, f = w2.w_q_fprop.shape[1:]
        x_q_EMD, x_scales_ES = self._operand(rows, d)
        h2_q_EMF, h2_scales_ES = self._operand(rows, f)
        total = e * rows
        w13_q_EFD = w13.w_q_fprop
        w13_scales_ES = w13.w_scale_fprop.view(torch.uint8).view(e, -1)
        if atom_rows is None:
            launch(
                kernels.gather_save_pairs,
                gather,
                x_q_EMD.view(torch.int64).view(total, d // 8),
                x_scales_ES.flatten(),
                counts,
                self.arena.view(torch.int32),
                self.arena.view(torch.uint8),
                _offset(plan13, ACTIVATION_COL_Q_OFFSET),
                _offset(plan13, ACTIVATION_COL_SCALE_OFFSET),
                rows,
                self.live,
                self._workers(d),
            )
            base = _offset(plan13, ACTIVATION_C_OFFSET)
            launch(
                kernels.mxfp8_batched_w13_rows_at,
                x_q_EMD,
                w13_q_EFD,
                x_scales_ES,
                w13_scales_ES,
                self.arena.view(torch.bfloat16),
                base,
                edges,
            )
            launch(
                kernels.gate_quant_tiles,
                None,
                h2_q_EMF.view(torch.int32).view(total, f // 4),
                h2_scales_ES.flatten(),
                counts,
                self.arena.view(torch.int64),
                self.arena.view(torch.uint8),
                base,
                _offset(plan2, ACTIVATION_COL_Q_OFFSET),
                _offset(plan2, ACTIVATION_COL_SCALE_OFFSET),
                rows,
                self.live,
                *self.gate,
                *tables,
            )
        else:
            # A training context under no_grad has neither saved columns nor an H1 owner.
            x_EMD = h2_q_EMF.new_empty((e, rows, d), dtype=torch.bfloat16)
            launch(
                kernels.gather_quant_rows,
                x_EMD.view(torch.int32).view(total, d // 32, 4, 4),
                x_q_EMD.view(torch.int32).view(total, d // 32, 4, 2),
                x_scales_ES.flatten(),
                x_EMD[0, 0].view(torch.int32),
                x_EMD[0, 0].view(torch.int16),
                gather,
                edges,
                counts,
                rows,
            )
            h1_EM2F = x_EMD.new_empty((e, rows, 2 * f))
            launch(
                mx._mxfp8_batched_rows,
                x_q_EMD,
                w13_q_EFD,
                x_scales_ES,
                w13_scales_ES,
                h1_EM2F,
                edges,
            )
            launch(
                mx._gate_quant_atoms,
                h1_EM2F.view(torch.int32).view(total, 2, f // 32, 4, 4),
                h2_q_EMF.view(torch.int32).view(total, f // 32, 4, 2),
                h2_scales_ES.flatten(),
                atom_rows,
                gather,
                *self.gate,
            )
        dests = peer_outputs(combine, self.world, self.owners.size(1), d)
        launch(
            mx._mxfp8_batched_peer_rows,
            h2_q_EMF,
            w2.w_q_fprop,
            h2_scales_ES,
            w2.w_scale_fprop.view(torch.uint8).view(e, -1),
            edges,
            self.codes,
            self.owners,
            *dests,
        )

    @contextmanager
    def _wgrad(
        self,
        gradient: tuple[torch.Tensor, torch.Tensor],
        plan: torch.Tensor,
        weight: _BlockscaledWeight,
        out: torch.Tensor | None,
        accumulate: bool,
        dtype: torch.dtype | None,
    ) -> Iterator[torch.Tensor]:
        """Schedule WGRAD beside the independent DGRAD and join before releasing its operands."""
        if out is None:
            out = torch.empty(
                weight.w_q_dgrad.shape,
                dtype=dtype or torch.bfloat16,
                device=self.counts.device,
            )
        stream = self.wgrad_stream
        caller = torch.cuda.current_stream(out.device)
        if stream is not None:
            stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                self._write_wgrad(gradient, plan, out, accumulate)
            yield out
        finally:
            # The parent retains the column tensors and owns the output allocation
            # until this join. Its allocator can then reuse either in stream order.
            if stream is not None:
                caller.wait_stream(stream)

    def _write_wgrad(
        self,
        gradient: tuple[torch.Tensor, torch.Tensor],
        plan: torch.Tensor,
        out: torch.Tensor,
        accumulate: bool,
    ) -> None:
        """Multiply retained columns into the prepared weight-gradient destination."""
        e, n, width = out.shape
        rows = self.codes.size(1)
        x_q_EKM, x_scales_ES = self._operand(width, rows)
        launch(
            kernels.read_columns_words,
            x_q_EKM.view(torch.int32),
            x_scales_ES.view(torch.int32).flatten(),
            self.arena.view(torch.int32).flatten(),
            _offset(plan, ACTIVATION_B_Q_OFFSET),
            _offset(plan, ACTIVATION_B_SCALE_OFFSET),
            self.counts,
            self.live,
        )
        grad_ENK = torch.empty_like(out, dtype=torch.float32) if accumulate else out
        offsets_E1 = torch.arange(
            0, (e + 1) * n, n, dtype=torch.int64, device=out.device
        )
        grad_q_ENM, grad_scales_ES = gradient
        launch(
            kernels.mxfp8_batched_wgrad,
            grad_q_ENM,
            x_q_EKM,
            grad_scales_ES,
            x_scales_ES,
            grad_ENK,
            offsets_E1,
            self.edges,
        )
        if accumulate:
            grad_ENK.add_(out)
            torch.where(
                (self.counts > 0)[:, None, None], grad_ENK.to(out.dtype), out, out=out
            )

    def backward_w2(
        self,
        w2: _BlockscaledWeight,
        gather: torch.Tensor,
        plan: torch.Tensor,
        out: torch.Tensor | None,
        accumulate: bool,
        dtype: torch.dtype | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the published weighted gradients and the retained H2 column operand."""
        e, n, width = w2.w_q_dgrad.shape
        rows = self.codes.size(1)
        grad_q_EMN, grad_scales_ES = self._operand(rows, n)
        grad_q_ENM, col_scales_ES = self._operand(n, rows)
        launch(
            kernels.gather_quant_pairs,
            gather,
            self.counts,
            grad_q_EMN.view(torch.int64).view(e * rows, n // 8),
            grad_scales_ES.flatten(),
            grad_q_ENM.view(torch.int32),
            col_scales_ES.flatten(),
            rows,
            self.live,
            self._workers(n),
        )
        with self._wgrad(
            (grad_q_ENM, col_scales_ES), plan, w2, out, accumulate, dtype
        ) as dw:
            grad_h2_EMF = grad_q_EMN.new_empty((e, rows, width), dtype=torch.bfloat16)
            launch(
                kernels.mxfp8_batched_dgrad_rows,
                grad_q_EMN,
                w2.w_q_dgrad,
                grad_scales_ES,
                w2.w_scale_dgrad.view(torch.uint8).view(e, -1),
                grad_h2_EMF,
                self.edges,
            )
        return dw, grad_h2_EMF

    def backward_w13(
        self,
        w13: _BlockscaledWeight,
        grad_h2_EMF: torch.Tensor,
        dgrad_plan: torch.Tensor,
        wgrad_plan: torch.Tensor,
        dispatch: SymmetricMemoryBuffer,
        out: torch.Tensor | None,
        accumulate: bool,
        dtype: torch.dtype | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiate the gate, contract W13 gradients and return input gradients to their owners."""
        e, n, width = w13.w_q_dgrad.shape
        rows = self.codes.size(1)
        grad_q_EMN, grad_scales_ES = self._operand(rows, n)
        grad_q_ENM, col_scales_ES = self._operand(n, rows)
        launch(
            kernels.gate_derivative_quant_tiles,
            self.arena.view(torch.int64),
            _offset(dgrad_plan, ACTIVATION_SOURCE_Y_OFFSET),
            grad_h2_EMF.view(torch.int64).view(e * rows, n // 8),
            self.counts,
            grad_q_EMN.view(torch.int32).view(e * rows, n // 4),
            grad_scales_ES.flatten(),
            grad_q_ENM.view(torch.int64),
            col_scales_ES.flatten(),
            rows,
            self.live,
            *self.gate,
            *self._table_args(True),
        )
        with self._wgrad(
            (grad_q_ENM, col_scales_ES), wgrad_plan, w13, out, accumulate, dtype
        ) as dw:
            dests = peer_outputs(dispatch, self.world, self.owners.size(1), width)
            launch(
                kernels.mxfp8_batched_dgrad_peer_rows,
                grad_q_EMN,
                w13.w_q_dgrad,
                grad_scales_ES,
                w13.w_scale_dgrad.view(torch.uint8).view(e, -1),
                self.edges,
                self.codes,
                self.owners,
                *dests,
            )
        return dw, dispatch.local()
