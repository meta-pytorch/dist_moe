# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Physical activation-slot configuration validation.

This module has no Triton or CuTe dependencies, so configuration and memory
planning can validate slot values without importing the activation planner.
"""


def _slot_values(
    value: int | tuple[int, ...],
    count: int,
    name: str,
    *,
    minimum: int,
) -> tuple[int, ...]:
    """Validate a scalar broadcast or immutable physical-slot tuple.

    Args:
        value: One value for all slots or one value per physical slot.
        count: Effective number of slots.
        name: Configuration field used in validation errors.
        minimum: Smallest permitted entry.

    Returns:
        Validated values in physical-slot order.

    Raises:
        TypeError: If an entry is not a non-boolean integer.
        ValueError: If the tuple length or an entry is invalid.
    """
    entries = value if isinstance(value, tuple) else (value,)
    if any(isinstance(entry, bool) or not isinstance(entry, int) for entry in entries):
        raise TypeError(f"{name} must be an integer or tuple of integers")
    if any(entry < minimum for entry in entries):
        raise ValueError(f"{name} entries must be >= {minimum}")
    if isinstance(value, tuple):
        if len(value) != count:
            raise ValueError(
                f"{name} requires exactly {count} entries, got {len(value)}"
            )
        return value
    return (value,) * count
