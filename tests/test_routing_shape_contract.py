# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Isolated fatal routing-contract tests."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import dist_moe
import pytest
import torch
import torch.distributed as dist

_EXPECTED_TRAP_ERRORS = (
    "device-side assert",
    "illegal instruction",
    "unspecified launch failure",
    "cudaerrorlaunchfailure (error code: 719)",
)


def _make_inputs(
    *,
    num_tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
    requires_grad: bool,
    local_experts: int = 1,
) -> tuple[torch.Tensor, ...]:
    """Create a local expert input tuple for a routing-safety worker."""
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    return (
        torch.randn(
            num_tokens,
            hidden_dim,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=requires_grad,
        ),
        torch.zeros(num_tokens, 1, dtype=torch.int64, device=device),
        torch.ones(
            num_tokens,
            1,
            dtype=torch.float32,
            device=device,
            requires_grad=requires_grad,
        ),
        torch.randn(
            local_experts,
            2 * intermediate_dim,
            hidden_dim,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=requires_grad,
        ),
        torch.randn(
            local_experts,
            hidden_dim,
            intermediate_dim,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=requires_grad,
        ),
    )


def _worker_block_scaled(
    enabled: bool, nvfp4: bool
) -> dist_moe.BlockScaledConfig | None:
    """Select the worker's prepared weight format and its public execution pipeline."""
    if not enabled:
        return None
    if nvfp4:
        return dist_moe.BlockScaledConfig(
            format=dist_moe.BlockScaledFormat.NVFP4, pipeline="mega"
        )
    return dist_moe.BlockScaledConfig()


@contextmanager
def _observe_blockscaled_route(enabled: bool):
    """Record which short routing launch raised its synchronous CUDA error."""
    if not enabled:
        yield
        return
    from dist_moe._helion import blockscaled

    def watch(kernel, marker):
        """Label an expected CUDA error at this launcher and propagate it."""
        original = kernel.run

        def observed(*args, **kwargs):
            """Associate the expected error with the launch that reported it."""
            try:
                return original(*args, **kwargs)
            except Exception as error:
                if any(
                    fragment in str(error).lower() for fragment in _EXPECTED_TRAP_ERRORS
                ):
                    print(marker, flush=True)
                raise

        return patch.object(kernel, "run", observed)

    with (
        watch(
            blockscaled._checked_direct_expert_rows,
            "EXPECTED_BLOCKSCALED_DIRECT_ROUTE_TRAP",
        ),
        watch(
            blockscaled._triton_check_bounded_routes,
            "EXPECTED_BLOCKSCALED_PREFLIGHT_TRAP",
        ),
    ):
        yield


def _run_routing_worker(args: argparse.Namespace) -> None:
    """Exercise a header mismatch or capacity overflow in an isolated process.

    Mismatched peers must all trap. A receive overflow can affect just one
    rank, so that worker must propagate the launch failure to torchrun.
    General routing checks capacity before placement. Direct routing
    checks it in the same launch and masks out-of-bounds stores.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    if args.capacity_overflow:
        inference = args.overflow_inference
        block_scaled = args.block_scaled
        local_experts = 2 if args.helion and block_scaled else 1
        default_tokens = 512 if block_scaled else 8
        max_num_tokens = args.tokens if args.tokens is not None else default_tokens
        num_tokens = max_num_tokens
        width = 256 if args.helion or block_scaled else 128
        capacity_factor = 0.5
    else:
        inference = args.inference
        block_scaled = args.block_scaled or (inference and not args.helion)
        local_experts = args.local_experts
        max_num_tokens = args.tokens if args.tokens is not None else 4
        num_tokens = max_num_tokens - int(local_rank == 1)
        width = 256 if args.helion else 128
        capacity_factor = 1.0
    config = dist_moe.Config(
        backend="helion" if args.helion else "native",
        max_num_local_input_tokens=max_num_tokens,
        hidden_dim=width,
        intermediate_dim=width,
        top_k=1,
        num_experts=dist.get_world_size() * local_experts,
        max_moe_layers_per_activation_slot=1,
        device_scratch_capacity_factor=capacity_factor,
        num_activation_slots=0 if inference else 1,
        block_scaled=_worker_block_scaled(block_scaled, args.nvfp4),
        inference=inference,
    )
    context = dist_moe.create_context(
        group=dist.group.WORLD,
        config=config,
        device=device,
    )
    x_TD, topk_expert_ids_TK, topk_scores_TK, w13_EFD, w2_EDF = _make_inputs(
        num_tokens=num_tokens,
        hidden_dim=width,
        intermediate_dim=width,
        requires_grad=not inference,
        local_experts=local_experts,
    )
    if args.capacity_overflow and local_experts == 2:
        # Split the receive across experts so it needs one more padded atom.
        topk_expert_ids_TK[0, 0] = 1
    if inference and block_scaled:
        assert config.block_scaled is not None
        w13_weight = dist_moe.prepare_block_scaled_weight(
            w13_EFD,
            config.block_scaled,
            inference=True,
            fuse_swiglu=args.nvfp4,
        )
        w2_weight = dist_moe.prepare_block_scaled_weight(
            w2_EDF, config.block_scaled, inference=True
        )
    else:
        w13_weight, w2_weight = w13_EFD, w2_EDF

    observation = nullcontext()
    if args.helion and block_scaled and not args.capacity_overflow:
        from dist_moe._helion import blockscaled

        original = blockscaled.launch

        def watched(kernel, *operands):
            """Record private and committed routing work before the synchronous device fault."""
            name = kernel.fn.__name__
            print(f"ROUTING_ENTRY {name}", flush=True)
            result = original(kernel, *operands)
            if name == "snapshot_chunks":
                snapshot, _, valid = result
                self_valid = valid.cpu().tolist()
                assert not all(self_valid)
                for peer, matches in enumerate(self_valid):
                    if not matches:
                        assert bool((snapshot[peer] == -1).all())
                print("INVALID_PEER_SNAPSHOT_IS_PADDING", flush=True)
            return result

        observation = patch.object(blockscaled, "launch", watched)
    try:
        with (
            observation,
            _observe_blockscaled_route(args.helion and block_scaled),
            torch.no_grad() if inference else torch.enable_grad(),
        ):
            dist_moe.routed_experts(
                x_TD,
                topk_expert_ids_TK,
                topk_scores_TK,
                w13_weight,
                w2_weight,
                context,
            )
        torch.cuda.synchronize(device)
    except Exception as error:
        if not any(
            fragment in str(error).lower() for fragment in _EXPECTED_TRAP_ERRORS
        ):
            raise
        if args.capacity_overflow:
            print("EXPECTED_DIST_MOE_SCRATCH_CAPACITY_TRAP", flush=True)
            raise
        print("EXPECTED_DIST_MOE_TOKEN_COUNT_TRAP", flush=True)
        return
    raise AssertionError("invalid routing metadata did not trigger a device trap")


def _run_invalid_expert_id_worker(*, block_scaled: bool, expert_id: int) -> None:
    """Enable debug validation and require one invalid ID to device-trap."""
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    num_tokens, hidden_dim, intermediate_dim = 128, 256, 256
    config = dist_moe.Config(
        max_num_local_input_tokens=num_tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        top_k=1,
        num_experts=dist.get_world_size(),
        max_moe_layers_per_activation_slot=1,
        num_activation_slots=0 if block_scaled else 1,
        block_scaled=dist_moe.BlockScaledConfig() if block_scaled else None,
        inference=block_scaled,
    )
    context = dist_moe.create_context(
        group=dist.group.WORLD,
        config=config,
        device=device,
    )
    x_TD, topk_expert_ids_TK, topk_scores_TK, w13_EFD, w2_EDF = _make_inputs(
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        requires_grad=False,
    )
    topk_expert_ids_TK.fill_(expert_id)
    if block_scaled:
        assert config.block_scaled is not None
        w13_operand = dist_moe.prepare_block_scaled_weight(
            w13_EFD,
            config.block_scaled,
            inference=True,
        )
        w2_operand = dist_moe.prepare_block_scaled_weight(
            w2_EDF,
            config.block_scaled,
            inference=True,
        )
    else:
        w13_operand, w2_operand = w13_EFD, w2_EDF
    with torch.no_grad():
        dist_moe.routed_experts(
            x_TD,
            topk_expert_ids_TK,
            topk_scores_TK,
            w13_operand,
            w2_operand,
            context,
            options=dist_moe.ExecutionOptions(validate_expert_ids=True),
        )
    torch.cuda.synchronize(device)
    raise AssertionError("invalid expert ID did not trigger a device trap")


def _helion_routing_worker(*args: str) -> tuple[int, str]:
    """Attribute each deliberate trap to the failing guard in isolated two-rank workers."""
    supported = ((10, 3),) if "--block-scaled" in args else ((10, 0), (10, 3))
    if torch.cuda.device_count() < 2 or any(
        torch.cuda.get_device_capability(rank) not in supported for rank in range(2)
    ):
        pytest.skip(f"Helion routing requires two devices in {supported}")
    pytest.importorskip("helion.dist_moe")
    # A later CuTe launch could otherwise report the guard's asynchronous error.
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--local-addr=127.0.0.1",
            "--nproc-per-node=2",
            str(Path(__file__).resolve()),
            "--worker",
            "--helion",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"},
    )
    output = completed.stdout + completed.stderr
    assert "illegal memory access" not in output.lower(), output
    return completed.returncode, output


@pytest.mark.gpus_needed_2
@pytest.mark.gb10x
@pytest.mark.parametrize("mismatch", (True, False))
def test_helion_training_bounded_routing_errors(mismatch: bool) -> None:
    """Keep native token-count and numeric capacity diagnostics on the two-rank packed route."""
    status, output = _helion_routing_worker(
        "--training" if mismatch else "--capacity-overflow"
    )
    if mismatch:
        assert status == 0, output
        assert output.count("EXPECTED_DIST_MOE_TOKEN_COUNT_TRAP") == 2, output
        assert "DistMoE scratch capacity exceeded" not in output, output
    else:
        assert status != 0, output
        assert "EXPECTED_DIST_MOE_SCRATCH_CAPACITY_TRAP" in output, output
        assert "DistMoE scratch capacity exceeded" in output, output
        assert "required_receive_rows: 16" in output, output
        assert "total_scratch_capacity_rows: 4" in output, output


@pytest.mark.gpus_needed_2
@pytest.mark.gb10x
@pytest.mark.parametrize(
    ("tokens", "inference", "required", "available", "nvfp4", "short_route"),
    (
        (256, True, 640, 256, False, "direct"),
        (256, False, 640, 256, False, "preflight"),
        (1024, True, 2176, 640, False, None),
        (1024, False, 2176, 640, False, None),
        pytest.param(256, True, 640, 256, True, "direct", id="nvfp4-short"),
    ),
)
def test_helion_blockscaled_padded_receive_diagnostic(
    tokens, inference, required, available, nvfp4, short_route
):
    """Check padded receive counts and identify the failing short route or preflight."""
    status, output = _helion_routing_worker(
        "--block-scaled",
        "--capacity-overflow",
        "--tokens",
        str(tokens),
        *(["--nvfp4"] if nvfp4 else []),
        *(["--overflow-inference"] if inference else []),
    )
    assert ("EXPECTED_BLOCKSCALED_DIRECT_ROUTE_TRAP" in output) == (
        short_route == "direct"
    ), output
    assert ("EXPECTED_BLOCKSCALED_PREFLIGHT_TRAP" in output) == (
        short_route == "preflight"
    ), output
    assert status != 0, output
    for message in (
        "EXPECTED_DIST_MOE_SCRATCH_CAPACITY_TRAP",
        "DistMoE scratch capacity exceeded",
        f"required_receive_rows: {required}",
        f"total_scratch_capacity_rows: {available}",
    ):
        assert message in output, output
    if nvfp4 and short_route == "direct":
        # Only rank zero overflows. The metadata CTA reports once for all
        # of its data CTAs.
        assert output.count(f"required_receive_rows: {required}") == 1, output


@pytest.mark.gpus_needed_2
@pytest.mark.gb10x
@pytest.mark.parametrize(
    ("tokens", "experts", "private_snapshot", "nvfp4", "direct"),
    (
        (16, 2, False, False, True),
        (16, 8, False, False, False),
        (1024, 2, True, False, False),
        pytest.param(16, 2, False, True, True, id="nvfp4-short"),
    ),
)
def test_helion_blockscaled_headers_precede_placement(
    tokens: int, experts: int, private_snapshot: bool, nvfp4: bool, direct: bool
) -> None:
    """Require mismatched ranks to trap on either capacity class.

    Separate placement must stay unlaunched. For either direct-wire format,
    its marker attributes the synchronous trap to the checked CTA.
    """
    status, output = _helion_routing_worker(
        "--block-scaled",
        "--inference",
        "--tokens",
        str(tokens),
        "--local-experts",
        str(experts),
        *(["--nvfp4"] if nvfp4 else []),
    )
    assert "DistMoE scratch capacity exceeded" not in output, output
    expected_direct_errors = 2 if direct else 0
    assert (
        output.count("EXPECTED_BLOCKSCALED_DIRECT_ROUTE_TRAP") == expected_direct_errors
    ), output
    assert status == 0 and output.count("EXPECTED_DIST_MOE_TOKEN_COUNT_TRAP") == 2, (
        output
    )
    assert (
        "ROUTING_ENTRY place" not in output
        and "ROUTING_ENTRY layout_chunks" not in output
    ), output
    assert ("INVALID_PEER_SNAPSHOT_IS_PADDING" in output) == private_snapshot, output


@pytest.mark.gpus_needed_4
@pytest.mark.gb10x
@pytest.mark.parametrize("inference", (False, True))
def test_unequal_peer_token_counts_trap_before_routing(inference: bool) -> None:
    """Prove both routing pipelines fail before consuming mismatched metadata."""
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nproc-per-node=4",
        str(Path(__file__).resolve()),
        "--worker",
        "--inference" if inference else "--training",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert output.count("EXPECTED_DIST_MOE_TOKEN_COUNT_TRAP") == 4, output
    assert "DistMoE scratch capacity exceeded" not in output, output


@pytest.mark.gpus_needed_4
@pytest.mark.gb10x
@pytest.mark.parametrize(
    ("block_scaled", "inference"),
    ((False, False), (False, True), (True, True), (True, False)),
)
def test_scratch_capacity_overflow_traps_before_execution(
    block_scaled: bool,
    inference: bool,
) -> None:
    """Prove over-capacity routing traps with its diagnostic in every mode.

    Cases cover BF16 and block-scaled training (general routing) and BF16 and
    block-scaled inference (direct-decode routing). Each run must print the
    capacity diagnostic and fail through the trap rather than an illegal
    memory access. That does not prove no pointer was written past the
    receive-capacity-sized tables: a stray write inside a neighbouring
    allocation does not fault. The bound on those stores comes from the
    routing kernels themselves.
    """
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nproc-per-node=4",
        str(Path(__file__).resolve()),
        "--worker",
        "--capacity-overflow",
        *(["--block-scaled"] if block_scaled else []),
        *(["--overflow-inference"] if inference else []),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert "EXPECTED_DIST_MOE_SCRATCH_CAPACITY_TRAP" in output, output
    assert "DistMoE scratch capacity exceeded" in output, output
    assert "required_receive_rows:" in output, output
    assert "total_scratch_capacity_rows:" in output, output
    assert "illegal memory access" not in output.lower(), output


@pytest.mark.gpus_needed_4
@pytest.mark.gb10x
@pytest.mark.parametrize(
    ("block_scaled", "expert_id"),
    ((False, -2), (True, 4)),
)
def test_debug_expert_id_validation_traps(
    block_scaled: bool,
    expert_id: int,
) -> None:
    """Cover fused dense and routing-only publication validation."""
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nproc-per-node=4",
        str(Path(__file__).resolve()),
        "--worker",
        f"--invalid-id={expert_id}",
        *(["--block-scaled"] if block_scaled else []),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert "DistMoE expert ID is outside [-1, num_experts)" in output, output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--training", action="store_true")
    mode.add_argument("--inference", action="store_true")
    mode.add_argument("--capacity-overflow", action="store_true")
    mode.add_argument("--invalid-id", type=int)
    parser.add_argument("--helion", action="store_true")
    parser.add_argument("--nvfp4", action="store_true")
    parser.add_argument("--block-scaled", action="store_true")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--local-experts", type=int, default=1)
    parser.add_argument("--overflow-inference", action="store_true")
    args = parser.parse_args()
    if args.invalid_id is not None:
        _run_invalid_expert_id_worker(
            block_scaled=args.block_scaled,
            expert_id=args.invalid_id,
        )
    else:
        _run_routing_worker(args)
