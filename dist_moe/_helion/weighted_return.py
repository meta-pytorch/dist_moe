# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Packed reduction of two weighted BF16 inference rows."""

from __future__ import annotations

import torch
import triton

from ..kernels._tensor_views import _read_only_kernel_input
from ..kernels.pdl import pdl_enabled
from ..kernels.triton.broadcast_n_reduction import SCALE_AND_SUM_TILE_D_MAX_TOKENS
from . import packed_return

# Paired return-kernel measurements cover short K=2 rows through this width.
_PACKED_RETURN_MAX_COLUMNS = 4096


def supports_weighted_return_pair(
    rows_MD: torch.Tensor, scores_TK: torch.Tensor, output_dtype: torch.dtype
) -> bool:
    """Select the packed BF16 reducer within its measured short-row range.

    Args:
        rows_MD: Local expert output with shape [T*K, D].
        scores_TK: Route weights with shape [T, K].
        output_dtype: The caller's requested result dtype.

    Returns:
        Whether this return fits the provider and the current native FP-fusion
        setting. Native Triton caches previously compiled specializations.
    """
    tokens, topk = scores_TK.shape
    columns = rows_MD.size(1)
    return (
        output_dtype is torch.bfloat16
        and rows_MD.dtype is torch.bfloat16
        and scores_TK.dtype in (torch.float32, torch.bfloat16)
        and topk == 2
        and columns % 2 == 0
        and rows_MD.storage_offset() % 2 == 0
        and tokens <= SCALE_AND_SUM_TILE_D_MAX_TOKENS
        and columns <= _PACKED_RETURN_MAX_COLUMNS
        and pdl_enabled()
        and triton.knobs.language.default_fp_fusion
    )


def weighted_return_pair(
    rows_MD: torch.Tensor, scores_TK: torch.Tensor, ids_TK: torch.Tensor
) -> torch.Tensor:
    """Reduce two BF16 expert rows in the native fused FP32 weighting order.

    Args:
        rows_MD: Contiguous expert output with shape [2*T, D].
        scores_TK: The [T, 2] FP32 or BF16 weights.
        ids_TK: The [T, 2] expert IDs. Negative slots contribute zero.

    Returns:
        A new contiguous [T, D] BF16 result.
    """
    tokens, topk = scores_TK.shape
    output_TD = rows_MD.new_empty((tokens, rows_MD.size(1)))
    return packed_return(
        rows_MD.view(tokens, topk, -1),
        _read_only_kernel_input(scores_TK),
        _read_only_kernel_input(ids_TK),
        output_TD,
    )
