# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the matched activation benchmark's policy."""

import unittest

import torch
from benchmarks.swiglu import (
    ACTIVATIONS,
    GRADIENT_INPUTS,
    FORMATS,
    make_config,
    make_inputs,
    parse_args,
    selected_activations,
    snapshot_gradients,
)


class SwigluBenchmarkTest(unittest.TestCase):
    """Keep timing windows and activation comparisons reproducible."""

    def test_rejects_empty_windows(self) -> None:
        """Do not report throughput from zero work or an uncompiled first step."""
        for field in ("warmup", "windows", "steps-per-window"):
            with self.subTest(field=field), self.assertRaises(SystemExit):
                parse_args([f"--{field}", "0"])

    def test_activations_share_memory_and_gradient_policy(self) -> None:
        """Only activation arithmetic changes within one matched comparison."""
        args = parse_args([])
        for activation in ACTIVATIONS:
            with self.subTest(activation=activation):
                config = make_config(args, activation)
                self.assertEqual(config.activation_slot_capacity_factor, 1.0)
                self.assertEqual(config.device_scratch_capacity_factor, 1.0)
                self.assertEqual(config.num_activation_slots, 1)
                self.assertEqual(config.wgrad_dtype, torch.bfloat16)
                self.assertIsNone(config.vmm)
                self.assertEqual(config.situ_glu_gate_beta, 4.0)
                self.assertEqual(config.situ_glu_up_beta, 25.0)

    def test_gradient_snapshots_are_independent(self) -> None:
        """CPU snapshots preserve exact values without aliasing live gradients."""
        inputs = tuple(torch.zeros(2, requires_grad=True) for _ in range(6))
        for index, _ in GRADIENT_INPUTS:
            inputs[index].grad = torch.full_like(inputs[index], float(index + 1))
        snapshots = snapshot_gradients(inputs)
        for (index, _), snapshot in zip(GRADIENT_INPUTS, snapshots, strict=True):
            torch.testing.assert_close(snapshot, inputs[index].grad, rtol=0, atol=0)
            inputs[index].grad.zero_()
            torch.testing.assert_close(
                snapshot, torch.full_like(snapshot, float(index + 1)), rtol=0, atol=0
            )

    def test_missing_gradients_identify_the_required_input(self) -> None:
        """Every missing input, score, or weight gradient gets a clear error."""
        for missing_index, name in GRADIENT_INPUTS:
            with self.subTest(input=name):
                inputs = tuple(torch.zeros(2, requires_grad=True) for _ in range(6))
                for index, _ in GRADIENT_INPUTS:
                    if index != missing_index:
                        inputs[index].grad = torch.ones_like(inputs[index])
                with self.assertRaisesRegex(
                    RuntimeError, rf"{name}\.grad \(input {missing_index}\)"
                ):
                    snapshot_gradients(inputs)

    def test_fast_math_is_explicit_and_mxfp8_only(self) -> None:
        """Do not silently change BF16 precision to match a fused backend."""
        with self.assertRaises(SystemExit):
            parse_args(["--fast-math", "--pipeline", "bf16"])
        for pipeline in ("staged", "mega"):
            args = parse_args(["--pipeline", pipeline, "--fast-math"])
            for activation in ACTIVATIONS:
                config = make_config(args, activation)
                self.assertEqual(config.block_scaled.pipeline, pipeline)
                self.assertTrue(config.block_scaled.fast_math)

    def test_rejects_unsupported_inference_options(self) -> None:
        """Reject a format or option the selected path does not run."""
        for argv in (
            ["--format", "nvfp4"],
            ["--pipeline", "mega", "--format", "nvfp4"],
            ["--pipeline", "mega", "--weight-only", "--inference"],
            [
                "--pipeline",
                "staged",
                "--format",
                "nvfp4",
                "--weight-only",
                "--inference",
            ],
            ["--pipeline", "mega", "--format", "nvfp4", "--inference", "--fast-math"],
            ["--layers", "2"],
            ["--inference", "--layers", "0"],
            ["--inference", "--fake-ep-size", "2"],
        ):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parse_args(argv)

    def test_inference_shares_shape_and_scratch_policy(self) -> None:
        """Inference keeps the training shape and scratch, without saved slots."""
        nvfp4 = ["--pipeline", "mega", "--format", "nvfp4", "--inference"]
        cases = (
            (["--inference"], None, ACTIVATIONS),
            (["--pipeline", "mega", "--inference"], "mxfp8", ACTIVATIONS),
            (nvfp4, "nvfp4", ("swiglu", "swiglu_clamped")),
            ([*nvfp4, "--weight-only", "--layers", "8"], "nvfp4", ("swiglu",)),
        )
        for argv, block_format, activations in cases:
            with self.subTest(argv=argv):
                args = parse_args(argv)
                self.assertEqual(args.format, block_format)
                self.assertEqual(selected_activations(args), activations)
                config = make_config(args, activations[0])
                self.assertTrue(config.inference)
                self.assertEqual(config.num_activation_slots, 0)
                self.assertEqual(config.device_scratch_capacity_factor, 1.0)
                self.assertIsNone(config.vmm)
                if block_format is None:
                    self.assertIsNone(config.block_scaled)
                    continue
                self.assertIs(config.block_scaled.format, FORMATS[block_format])
                self.assertEqual(
                    config.block_scaled.weight_only, "--weight-only" in argv
                )

    def test_routes_balance_over_the_group(self) -> None:
        """Small decode calls keep every expert's route count equal."""
        argv = ["--tokens", "8", "--experts", "128", "--top-k", "8"]
        args = parse_args([*argv, "--hidden", "256", "--intermediate", "256"])
        counts = torch.zeros(args.experts, dtype=torch.int64)
        for rank in range(4):
            ids_TK = make_inputs(args, rank, 4, torch.device("cpu"), False)[1]
            for row in ids_TK:
                self.assertEqual(len(set(row.tolist())), args.top_k)
            counts += torch.bincount(ids_TK.flatten(), minlength=args.experts)
        torch.testing.assert_close(counts, torch.full_like(counts, 2))
        with self.assertRaisesRegex(ValueError, "divisible by expert count"):
            make_inputs(args, 0, 1, torch.device("cpu"), False)

    def test_weight_only_trains_with_bf16_policy(self) -> None:
        """W4A16 training keeps the training slots, scratch and WGRAD dtype."""
        args = parse_args(["--pipeline", "mega", "--format", "nvfp4", "--weight-only"])
        self.assertEqual(selected_activations(args), ("swiglu", "swiglu_clamped"))
        for activation in selected_activations(args):
            with self.subTest(activation=activation):
                config = make_config(args, activation)
                self.assertFalse(config.inference)
                self.assertEqual(config.num_activation_slots, 1)
                self.assertEqual(config.activation_slot_capacity_factor, 1.0)
                self.assertEqual(config.wgrad_dtype, torch.bfloat16)
                self.assertTrue(config.block_scaled.weight_only)
                self.assertIs(config.block_scaled.format, FORMATS["nvfp4"])
