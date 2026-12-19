# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared kernel dispatch and conditional CUDA graph capture for Helion experts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from ..formats import canonical_situ_glu, canonical_swiglu_clamp

if TYPE_CHECKING:
    from ..api import Config

try:
    from helion.dist_moe.kernels import run_kernel as launch
    from helion.dist_moe.weighted_return import weighted_return_pair as packed_return
except ModuleNotFoundError as error:
    if error.name not in {
        "helion",
        "helion.dist_moe",
        "helion.dist_moe.kernels",
        "helion.dist_moe.weighted_return",
    }:
        raise
    raise ImportError(
        "Install dist-moe[helion] to use Helion 1.6.4 or newer"
    ) from error

__all__ = [
    "Gate",
    "conditional_replay",
    "config_gate",
    "gate_options",
    "launch",
    "packed_return",
]


Gate = tuple[bool, float, float, bool, float, float]


def gate_options(
    activation: str, alpha: float, limit: float, gate_beta: float, up_beta: float
) -> Gate:
    """Resolve activation constants for forward and backward kernel bindings."""
    return (
        *canonical_swiglu_clamp(activation == "swiglu_clamped", alpha, limit),
        *canonical_situ_glu(activation == "situ_glu", gate_beta, up_beta),
    )


def config_gate(config: Config) -> Gate:
    """Use identical parameter types for projections and precomputed gate tables."""
    return gate_options(
        config.activation,
        config.swiglu_alpha,
        config.swiglu_limit,
        config.situ_glu_gate_beta,
        config.situ_glu_up_beta,
    )


@contextmanager
def conditional_replay(condition_1: torch.Tensor | None) -> Iterator[bool]:
    """Yield whether recomputation runs inside a device-side CUDA graph IF."""
    graph_type = torch.cuda.CUDAGraph
    if (
        condition_1 is None
        or not torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_device() != condition_1.device.index
        or torch.cuda.get_allocator_backend() != "native"
        or not all(
            callable(getattr(graph_type, name, None))
            for name in (
                "get_currently_capturing_graph",
                "begin_capture_to_if_node",
                "end_capture_to_conditional_node",
            )
        )
    ):
        yield False
        return
    try:
        graph = graph_type.get_currently_capturing_graph()
    except RuntimeError as error:
        if "get_currently_capturing_graph() can be used only" not in str(error):
            raise
        yield False
        return
    try:
        graph.begin_capture_to_if_node(condition_1.reshape(()).to(torch.bool))
    except RuntimeError as error:
        if "graph_capture_record_stream_reuse:True" not in str(
            error
        ) or "does not work with conditional" not in str(error):
            raise
        yield False
        return
    try:
        yield True
    finally:
        graph.end_capture_to_conditional_node()
