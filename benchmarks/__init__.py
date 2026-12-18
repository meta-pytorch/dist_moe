# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone, reproducible Dist-MoE measurements; execute with ``python -m benchmarks.run``."""

# The campaign requires stock ProcessGroupNCCL; PyTorch builds that default to
# NCCL2 need this set before torch is imported.
import os as _os

_os.environ["TORCH_DIST_USE_NCCL2"] = "0"
