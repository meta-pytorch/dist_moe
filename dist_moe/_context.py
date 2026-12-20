# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Process-local context lookup and shared expert-weight shape helpers."""

from __future__ import annotations

from typing import cast, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import is_fake

if TYPE_CHECKING:
    from .api import Context


_CONTEXTS: dict[str, object] = {}


def _register_context(context_id: str, context: Context) -> None:
    """Register a process-local execution context.

    Args:
        context_id: Identifier assigned during context construction.
        context: Live distributed MoE context.
    """
    _CONTEXTS[context_id] = context


def _unregister_context(context_id: str) -> None:
    """Remove a process-local execution context if it is registered.

    Args:
        context_id: Identifier assigned during context construction.
    """
    _CONTEXTS.pop(context_id, None)


def _get_context(context_id: str) -> Context:
    """Resolve a live process-local execution context.

    Args:
        context_id: Identifier assigned during context construction.

    Returns:
        Live distributed MoE context.

    Raises:
        RuntimeError: If the context is missing or closed.
    """
    # Context teardown is forbidden while an invocation is live. CPython dict
    # lookup is atomic under the GIL, so reads need no per-invocation lock.
    context = cast("Context | None", _CONTEXTS.get(context_id))
    if context is None or context._closed:
        raise RuntimeError(f"distributed MoE context {context_id} is not live")
    return context


def _reshape_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    context: Context,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return grouped expert views while preserving logical ownership.

    Args:
        w13: Fused gate/up weight in flattened, grouped, or gate-axis form.
        w2: Down-projection weight in flattened or grouped form.
        context: Execution context defining local expert dimensions.

    Returns:
        Three-dimensional grouped ``w13`` and ``w2`` views.

    Raises:
        ValueError: If the two weight layouts are incompatible.
    """
    if w13.ndim == 3 and w2.ndim == 3:
        return w13, w2
    if w13.ndim == 4 and w2.ndim == 3:
        if w13.shape[1] != 2:
            raise ValueError("gate-axis w13 must have shape [E, 2, F, D]")
        if not w13.is_contiguous():
            raise ValueError("gate-axis w13 must be contiguous")
        return w13.flatten(1, 2), w2
    if w13.ndim == 2 and w2.ndim == 2:
        num_local_experts = context.config.num_experts // dist.get_world_size(
            context.group
        )
        hidden = context.hidden_dim
        intermediate = context.config.intermediate_dim
        if w13.shape != (num_local_experts * 2 * intermediate, hidden):
            raise ValueError("flattened W13 must have shape [E_local * 2F, D]")
        if w2.shape != (num_local_experts * hidden, intermediate):
            raise ValueError("flattened W2 must have shape [E_local * D, F]")
        return (
            w13.unflatten(0, (num_local_experts, 2 * intermediate)),
            w2.unflatten(0, (num_local_experts, hidden)),
        )
    raise ValueError("w13 and w2 use incompatible expert-weight layouts")


def _validate_weight_dimensions(
    w13_EFD: torch.Tensor,
    w2_EDF: torch.Tensor,
    context: Context,
) -> None:
    """Check the logical expert dimensions shared by prepared and BF16 weights."""
    world_size = dist.get_world_size(context.group)
    num_local_experts = context.config.num_experts // world_size
    if w13_EFD.ndim != 3 or w2_EDF.ndim != 3:
        raise ValueError("w13_EFD and w2_EDF must be three-dimensional expert weights")
    if w13_EFD.shape[0] != num_local_experts or w2_EDF.shape[0] != num_local_experts:
        raise ValueError(f"weights must contain {num_local_experts} local experts")
    if w13_EFD.shape[1] != 2 * w2_EDF.shape[2]:
        raise ValueError(
            "w13_EFD output dimension must be twice w2_EDF's input dimension"
        )
    if w2_EDF.shape[2] != context.config.intermediate_dim:
        raise ValueError(
            "weight intermediate dimension does not match "
            f"config.intermediate_dim={context.config.intermediate_dim}"
        )
    if w13_EFD.shape[2] != context.hidden_dim or w2_EDF.shape[1] != context.hidden_dim:
        raise ValueError("weight hidden dimensions do not match the context")


def _validate_compute_weights(
    w13_EFD: torch.Tensor,
    w2_EDF: torch.Tensor,
    context: Context,
    device: torch.device,
) -> None:
    """Validate the BF16 compute weights after any user preprocessing."""
    if w13_EFD.dtype != torch.bfloat16 or w2_EDF.dtype != torch.bfloat16:
        raise TypeError("w13_EFD and w2_EDF compute weights must use torch.bfloat16")
    _validate_weight_dimensions(w13_EFD, w2_EDF, context)
    if w13_EFD.device != device or w2_EDF.device != device:
        raise ValueError("all operation tensors must reside on the same CUDA device")
    if not w13_EFD.is_contiguous() or not w2_EDF.is_contiguous():
        raise ValueError("all operation tensors must be contiguous")


def _aligned_bf16_weight(weight_ENK: torch.Tensor) -> torch.Tensor:
    """Provide the 16-byte base alignment and expert stride expected by TMA.

    Args:
        weight_ENK: Contiguous grouped BF16 compute weight.

    Returns:
        The input, an equivalent singleton-stride view, or an aligned copy
        when a nonzero storage offset misaligns the first element.
    """
    if not is_fake(weight_ENK) and weight_ENK.const_data_ptr() % 16:
        return weight_ENK.clone(memory_format=torch.contiguous_format)
    if weight_ENK.size(0) == 1 and weight_ENK.stride(0) != weight_ENK.numel():
        # PyTorch ignores singleton strides for contiguity. TMA encodes them.
        return weight_ENK.as_strided(
            weight_ENK.shape, (weight_ENK.numel(), weight_ENK.size(2), 1)
        )
    return weight_ENK
