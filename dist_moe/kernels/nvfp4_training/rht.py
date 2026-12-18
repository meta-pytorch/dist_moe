# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in the repository root.

# Ported from pytorch/ao at 82c6889c4a33041a7023467746b6a91da3e691d1.
# Keep numerical changes covered by the cross-library parity checks.

import functools
import math
import torch

DEFAULT_SIGN_VECTOR = (1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1)


def get_hadamard_matrix(
    hadamard_dimension: int, device, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Construct a 16x16 Hadamard matrix (scaled by 1/sqrt(16))."""
    if hadamard_dimension != 16:
        raise ValueError("Only hadamard dimension 16 is supported.")
    hadamard_scale = 1 / math.sqrt(hadamard_dimension)
    return (
        torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
                [1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1],
                [1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1],
                [1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1],
                [1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1],
                [1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1],
                [1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1],
                [1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1],
                [1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, 1],
                [1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, 1, 1],
                [1, -1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1],
                [1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1],
                [1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1],
                [1, 1, -1, -1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1],
                [1, -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1],
            ],
            dtype=dtype,
            device=device,
        )
        * hadamard_scale
    )


@functools.lru_cache(maxsize=None)
def get_rht_matrix(
    sign_vector: tuple[int, ...],
    device,
    dtype: torch.dtype,
    hadamard_dimension: int,
    /,
) -> torch.Tensor:
    """Construct an RHT matrix from an explicit sign vector. Avoid default arguments
    and require positional arguments to ensure lru_cache keys are unambiguous."""
    if len(sign_vector) != hadamard_dimension:
        raise ValueError(
            f"Expected sign_vector length {hadamard_dimension}, got {len(sign_vector)}"
        )
    signs = torch.tensor(sign_vector, dtype=dtype, device=device)
    sign_matrix = signs * torch.eye(hadamard_dimension, dtype=dtype, device=device)
    return sign_matrix @ get_hadamard_matrix(
        hadamard_dimension, device=device, dtype=dtype
    )
