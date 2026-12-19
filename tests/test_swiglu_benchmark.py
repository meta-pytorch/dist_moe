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
    make_config,
    make_inputs,
    parse_args,
    snapshot_gradients,
    trace_name,
)


class SwigluBenchmarkTest(unittest.TestCase):
    """Keep timing windows and activation comparisons reproducible."""

    def test_trace_names_distinguish_matched_runs(self) -> None:
        """Comparing two installed backends in one directory keeps both traces."""
        self.assertEqual(trace_name(parse_args([]), "swiglu", 1), "bf16-swiglu-graph")
        args = ["--phase", "inference", "--shape", "decode"]
        runs = (
            [],
            ["--backend", "helion"],
            ["--routing", "padded"],
            ["--weight-layout", "canonical"],
        )
        self.assertEqual(
            len(
                {
                    trace_name(parse_args(args + run), "swiglu", ranks)
                    for run in runs
                    for ranks in (1, 2)
                }
            ),
            2 * len(runs),
        )

    def test_rejects_empty_windows(self) -> None:
        """Do not report throughput from zero work or an uncompiled first step."""
        for field in ("warmup", "windows", "steps-per-window"):
            with self.subTest(field=field), self.assertRaises(SystemExit):
                parse_args([f"--{field}", "0"])

    def test_inference_shapes_and_padded_routes(self) -> None:
        """Pinned shapes support overrides and padded slots have zero scale on every rank."""
        args = parse_args(
            [
                "--shape",
                "smoke",
                "--tokens",
                "8",
                "--backend",
                "helion",
                "--phase",
                "inference",
                "--routing",
                "padded",
            ]
        )
        cfg = make_config(args, "swiglu")
        self.assertEqual((args.tokens, args.hidden, args.intermediate), (8, 256, 256))
        self.assertTrue(cfg.inference)
        self.assertIsNone(cfg.activation_slot_capacity_factor)
        x, ids, scores, w13, w2, dy = make_inputs(args, 1, 2, torch.device("cpu"))
        self.assertFalse(any(t.requires_grad for t in (x, scores, w13, w2)))
        self.assertEqual(dy.numel(), 0)
        self.assertTrue(torch.all(ids[::4, -1] == -1))
        self.assertTrue(torch.all(scores[::4, -1] == 0))

    def test_concentrated_routes_preserve_each_destination_rank(self) -> None:
        """Concentration reuses local experts while each token still selects unique experts."""
        args = parse_args(["--shape", "smoke", "--routing", "balanced"])
        _, balanced, *_ = make_inputs(args, 0, 2, torch.device("cpu"))
        args.routing = "concentrated"
        _, concentrated, *_ = make_inputs(args, 0, 2, torch.device("cpu"))
        local = args.experts // 2
        self.assertTrue(torch.equal(concentrated // local, balanced // local))
        self.assertTrue(torch.all(concentrated[:, 0] != concentrated[:, 1]))
        self.assertLess(concentrated.unique().numel(), balanced.unique().numel())

    def test_concentrated_routes_wrap_at_an_odd_expert_count(self) -> None:
        """Each top-2 route has distinct experts when the balanced IDs wrap from 4 to 0."""
        args = parse_args(
            [
                "--shape",
                "smoke",
                "--tokens",
                "5",
                "--experts",
                "5",
                "--top-k",
                "2",
                "--routing",
                "concentrated",
            ]
        )
        _, ids_TK, *_ = make_inputs(args, 0, 1, torch.device("cpu"))
        self.assertTrue(torch.equal(ids_TK, torch.tensor([[0, 1]]).expand(5, 2)))

    def test_native_mega_interleaved_situ_inference(self) -> None:
        """Check the supported SiTU weight layouts for native MXFP8 and BF16."""
        options = [
            "--backend",
            "native",
            "--phase",
            "inference",
            "--weight-layout",
            "interleaved",
            "--activation",
            "situ_glu",
        ]
        self.assertEqual(
            parse_args([*options, "--pipeline", "mega"]).activation, "situ_glu"
        )
        with self.assertRaises(SystemExit):
            parse_args([*options, "--pipeline", "bf16"])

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
        for phase in ("training", "inference"):
            with self.subTest(phase=phase), self.assertRaises(SystemExit):
                parse_args(
                    [
                        "--backend",
                        "helion",
                        "--phase",
                        phase,
                        "--pipeline",
                        "staged",
                        "--fast-math",
                    ]
                )
        for pipeline in ("staged", "mega"):
            args = parse_args(["--pipeline", pipeline, "--fast-math"])
            for activation in ACTIVATIONS:
                config = make_config(args, activation)
                self.assertEqual(config.block_scaled.pipeline, pipeline)
                self.assertTrue(config.block_scaled.fast_math)
