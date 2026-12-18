# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in the repository root.

"""Native FP4 GEMM parity and distributed NVFP4 training regressions."""

import pytest
import torch
import torch.nn.functional as F
from dist_moe._nvfp4_training import _prepare_gemm, _quantize, prepare_weight, wgrad
from dist_moe.kernels.nvfp4_training.grouped import (
    _cutedsl_group_rht_amax_impl,
    _cutedsl_group_rht_quantize_row_col_impl,
)


def test_nvfp4_training_weight_fake_metadata():
    """Describe both weight orientations and FP32 factors without CUDA execution."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        weight = torch.empty((3, 512, 256), device="cuda", dtype=torch.bfloat16)
        row, row_sf, col, col_sf, factor = prepare_weight(weight)
    assert row.shape == (3, 512, 128)
    assert col.shape == (3, 256, 256)
    assert col.stride(1) == 1
    assert row_sf.shape == (1536, 16)
    assert col_sf.shape == (768, 32)
    assert factor.shape == (3,)
    assert factor.dtype == torch.float32


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_experts", [65, 65536])
def test_nvfp4_rht_sparse_expert_offsets_on_replay(num_experts):
    """Match compact expert amaxes and packed bytes with empty groups on replay."""
    x = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16)
    sizes = torch.tensor([128, 256, 128], device="cuda", dtype=torch.int32)
    compact_ends = sizes.cumsum(0, dtype=torch.int32)
    splits = torch.zeros(num_experts, device="cuda", dtype=torch.int32)
    active = torch.tensor([0, num_experts // 2, num_experts - 1], device="cuda")
    splits[active] = sizes
    ends = splits.cumsum(0, dtype=torch.int32)

    def run(offsets, groups):
        col_amax, row_amax = _cutedsl_group_rht_amax_impl(x, offsets, groups)
        packed = _cutedsl_group_rht_quantize_row_col_impl(
            x, offsets, row_amax, col_amax, groups
        )
        return (col_amax, row_amax), packed

    run(ends, num_experts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        maxima, packed = run(ends, num_experts)

    for groups in ([0, num_experts // 2, num_experts - 1], [1, 2, num_experts - 2]):
        active = torch.tensor(groups, device="cuda")
        splits.zero_()
        splits[active] = sizes
        ends.copy_(splits.cumsum(0, dtype=torch.int32))
        graph.replay()
        compact_maxima, compact_packed = run(compact_ends, sizes.numel())
        for actual, reference in zip(maxima, compact_maxima, strict=True):
            expected = torch.zeros_like(actual)
            expected[active] = reference
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for actual, reference in zip(packed, compact_packed, strict=True):
            torch.testing.assert_close(
                actual.view(torch.uint8), reference.view(torch.uint8), atol=0, rtol=0
            )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nvfp4_batched_weight_amax_on_replay():
    """Match independent weight preparation exactly after both maxima change."""
    from dist_moe._nvfp4_training import prepare_weight_pair

    w13 = torch.ones((2, 1536, 1024), device="cuda", dtype=torch.bfloat16)
    w2 = torch.ones((2, 1024, 768), device="cuda", dtype=torch.bfloat16)
    prepare_weight_pair(w13, w2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = prepare_weight_pair(w13, w2)

    for max13, max2 in [(5.5, 3.5), (2.0, float("inf")), (1.5, float("nan"))]:
        w13[0, -1, -1] = -max13
        w13[1].zero_()
        w2[1, -1, -1] = max2
        graph.replay()
        for actual, weight in zip(captured, (w13, w2), strict=True):
            expected = prepare_weight(weight)
            for result, reference in zip(actual[:-1], expected[:-1], strict=True):
                torch.testing.assert_close(
                    result.view(torch.uint8),
                    reference.view(torch.uint8),
                    atol=0,
                    rtol=0,
                )
            torch.testing.assert_close(
                actual[-1], expected[-1], atol=0, rtol=0, equal_nan=True
            )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("counts", [(128, 0, 256, 128), (0, 0, 0, 0)])
def test_nvfp4_planned_contractions_match_native(counts, stochastic):
    """Compare FP4 GEMMs to native PyTorch with empty experts and spare capacity.

    Unequal live expert extents distinguish whole-matrix and per-expert scale
    swizzles. The all-empty case proves zero WGRAD without reading absent bundles.
    Comparison allows BF16 rounding at the GEMM output, not quantization error.
    Local output descriptors alias the arena, and scatter descriptors use fewer
    rows than the full output capacity.
    """
    torch.manual_seed(12)
    capacity = 1024
    dim = 256
    n = 512
    splits = torch.tensor(counts, dtype=torch.int32, device="cuda")
    ends = splits.cumsum(0, dtype=torch.int32)
    x = torch.randn(capacity, dim, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(capacity, n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, n, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    row_bytes = capacity * dim // 2
    sf_bytes = capacity * dim // 16
    row_sf = row_bytes
    col_q = row_sf + 4 * sf_bytes + capacity * 4
    col_sf = col_q + row_bytes
    c_off = col_sf + sf_bytes + capacity * 4
    arena = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    table = torch.tensor(
        [0, -1, c_off, row_sf, -1, -1, -1, col_q, col_sf],
        device="cuda",
        dtype=torch.int64,
    )
    r, sf, factors = _quantize(x, splits, ends, arena, table)
    wq, wsf, wtq, wtsf, wf = prepare_weight(w)
    local_c, _, gemm = _prepare_gemm(r, sf, factors, wq, wsf, wf, splits, arena, table)
    gemm()
    assert local_c.shape == (capacity, n)
    assert local_c.data_ptr() == arena.data_ptr()
    live = sum(counts)
    actual = (
        arena[c_off : c_off + capacity * n * 2]
        .view(torch.bfloat16)
        .view(capacity, n)[:live]
        .clone()
    )
    # Scatter uses the identical BF16 epilogue, including padding/null rows.
    peer = torch.full((capacity + 2, n), 17.0, device="cuda", dtype=torch.bfloat16)
    row_ids = torch.arange(capacity, device="cuda", dtype=torch.int64)
    destinations = capacity - row_ids
    pointers = peer.data_ptr() + destinations * n * 2
    pointers[row_ids % 3 == 0] = 0
    scatter_c, _, gemm = _prepare_gemm(
        r,
        sf,
        factors,
        wq,
        wsf,
        wf,
        splits,
        arena,
        table,
        output_row_ptrs=pointers,
    )
    gemm()
    assert 0 < scatter_c.shape[0] < capacity
    assert scatter_c.shape[1] == n
    expected_peer = torch.full_like(peer, 17.0)
    valid = row_ids[:live] % 3 != 0
    expected_peer[destinations[:live][valid]] = actual[valid]
    torch.testing.assert_close(peer, expected_peer, atol=0, rtol=0)
    camax, ramax = _cutedsl_group_rht_amax_impl(x, ends, 4)
    c, cs, r, rs = _cutedsl_group_rht_quantize_row_col_impl(x, ends, ramax, camax, 4)
    _assert_planned_quantized_bytes(arena, table, counts, dim, r, rs, c, cs)
    args = dict(
        scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        offs=ends,
        output_dtype=torch.bfloat16,
    )
    reference = F.scaled_grouped_mm(
        r.view(torch.float4_e2m1fn_x2),
        wq.transpose(-2, -1),
        scale_a=[rs.view(capacity, dim // 16), ramax / 2688],
        scale_b=[wsf.view(4, -1), wf],
        **args,
    )[:live]
    torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.02)
    # Separate row and column bundles for dy, then WGRAD consumes both column bundles.
    table_dy = table + 1024 * 1024
    table_dy[1] = table_dy[4] = -1
    rng = None
    if stochastic:
        state = torch.cuda.get_rng_state()
        draws = torch.randint(0, 2**32, (2,), dtype=torch.int64, device="cuda")
        rng = torch.stack(
            (torch.zeros_like(draws[0]), draws[0], torch.ones_like(draws[0]), draws[1])
        )
        torch.cuda.set_rng_state(state)
    dy_row, dy_sf, dy_factors = _quantize(
        dy, splits, ends, arena, table_dy, stochastic=stochastic
    )
    local_dx, _, gemm = _prepare_gemm(
        dy_row, dy_sf, dy_factors, wtq, wtsf, wf, splits, arena, table_dy, dgrad=True
    )
    gemm()
    assert local_dx.shape == (capacity, dim)
    assert local_dx.data_ptr() == arena.data_ptr()
    actual_dx = (
        arena[c_off + 1024 * 1024 : c_off + 1024 * 1024 + capacity * dim * 2]
        .view(torch.bfloat16)
        .view(capacity, dim)[:live]
        .clone()
    )
    peer_dx = torch.full((capacity + 2, dim), 17.0, device="cuda", dtype=torch.bfloat16)
    dx_pointers = peer_dx.data_ptr() + destinations * dim * 2
    dx_pointers[row_ids % 3 == 0] = 0
    scatter_dx, _, gemm = _prepare_gemm(
        dy_row,
        dy_sf,
        dy_factors,
        wtq,
        wtsf,
        wf,
        splits,
        arena,
        table_dy,
        dgrad=True,
        output_row_ptrs=dx_pointers,
    )
    gemm()
    assert 0 < scatter_dx.shape[0] < capacity
    assert scatter_dx.shape[1] == dim
    expected_peer_dx = torch.full_like(peer_dx, 17.0)
    expected_peer_dx[destinations[:live][valid]] = actual_dx[valid]
    torch.testing.assert_close(peer_dx, expected_peer_dx, atol=0, rtol=0)
    wtable = torch.stack((table_dy[7], table[7], table[1], table_dy[8], table[8]))
    actual_dw = wgrad(arena, wtable, splits, capacity, n, dim)
    dcmax, drmax = _cutedsl_group_rht_amax_impl(dy, ends, 4)
    dc, dcs, dr, drs = _cutedsl_group_rht_quantize_row_col_impl(
        dy, ends, drmax, dcmax, 4, stochastic_rounding=stochastic, sr_rng=rng
    )
    _assert_planned_quantized_bytes(arena, table_dy, counts, n, dr, drs, dc, dcs)
    reference_dx = F.scaled_grouped_mm(
        dr.view(torch.float4_e2m1fn_x2),
        wtq,
        scale_a=[drs.view(capacity, n // 16), drmax / 2688],
        scale_b=[wtsf.view(4, -1), wf],
        **args,
    )[:live]
    torch.testing.assert_close(actual_dx, reference_dx, atol=0.02, rtol=0.02)
    reference_dw = F.scaled_grouped_mm(
        dc.view(torch.float4_e2m1fn_x2),
        c.view(torch.float4_e2m1fn_x2).t(),
        scale_a=[dcs.view(n, capacity // 16), dcmax / 2688],
        scale_b=[cs.view(dim, capacity // 16), camax / 2688],
        **args,
    )
    reference_dw[torch.tensor(counts, device="cuda") == 0] = 0
    torch.testing.assert_close(actual_dw, reference_dw, atol=0.1, rtol=0.02)


def _assert_planned_quantized_bytes(
    arena, offsets, counts, dim, row, row_sf, col, col_sf
):
    """Require exact codes and scales after direct writes and the column-layout change."""
    live = sum(counts)
    table = offsets.tolist()
    codes = live * dim // 2
    scales = live * dim // 16
    torch.testing.assert_close(
        arena[table[0] : table[0] + codes], row[:live].flatten(), atol=0, rtol=0
    )
    torch.testing.assert_close(
        arena[table[3] : table[3] + scales],
        row_sf.view(torch.uint8).flatten()[:scales],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        arena[table[7] : table[7] + codes].view(dim, live // 2),
        col[:, : live // 2],
        atol=0,
        rtol=0,
    )
    expected_sf = torch.empty(
        (dim // 128, live // 64, 32, 16), dtype=torch.uint8, device=arena.device
    )
    start = 0
    for count in counts:
        if count:
            block = col_sf.view(torch.uint8).flatten()[
                start * dim // 16 : (start + count) * dim // 16
            ]
            expected_sf[:, start // 64 : (start + count) // 64] = block.view(
                dim // 128, count // 64, 32, 16
            )
        start += count
    torch.testing.assert_close(
        arena[table[8] : table[8] + scales], expected_sf.flatten(), atol=0, rtol=0
    )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("save_columns", [False, True])
def test_direct_quantizer_preserves_unwritten_arena_bytes(enabled, save_columns):
    """Protect padding, unused capacity, and absent column slots from direct stores."""
    capacity, dim = 512, 256
    counts = (0, 128, 0, 256)
    live = sum(counts)
    row_q = 4096
    row_sf = row_q + capacity * dim // 2 + 4096
    col_q = row_sf + 4 * capacity * dim // 16 + capacity * 4 + 4096
    col_sf = col_q + capacity * dim // 2 + 4096
    size = col_sf + capacity * dim // 16 + capacity * 4 + 4096
    arena = torch.full((size,), 165, dtype=torch.uint8, device="cuda")
    table = torch.tensor(
        [
            row_q,
            -1,
            -1,
            row_sf,
            -1,
            -1,
            -1,
            col_q if save_columns else 0,
            col_sf if save_columns else 0,
        ],
        dtype=torch.int64,
        device="cuda",
    )
    splits = torch.tensor(counts, dtype=torch.int32, device="cuda")
    ends = splits.cumsum(0, dtype=torch.int32)
    condition = torch.tensor([int(enabled)], dtype=torch.int32, device="cuda")
    x = torch.randn((capacity, dim), dtype=torch.bfloat16, device="cuda")
    _quantize(
        x, splits, ends, arena, table, condition=condition, save_columns=save_columns
    )
    protected = torch.ones_like(arena, dtype=torch.bool)
    if enabled:
        protected[row_q : row_q + live * dim // 2] = False
        protected[row_sf : row_sf + live * dim // 16] = False
        if save_columns:
            protected[col_q : col_q + live * dim // 2] = False
            protected[col_sf : col_sf + live * dim // 16] = False
            start = 0
            for count in counts:
                if count:
                    factor = col_sf + live * dim // 16 + start * 4
                    protected[factor : factor + 4] = False
                start += count
    torch.testing.assert_close(
        arena[protected], torch.full_like(arena[protected], 165), atol=0, rtol=0
    )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nvfp4_prepared_training_weights_preserve_recipe():
    """Preserve exact training factors and both operands through public preparation.

    A fixed BF16 maximum exposes a one-ulp reciprocal round-trip difference.
    The training recipe must keep amax/2688 exactly, including when prepared,
    rather than reconstructing that factor from its rounded reciprocal.
    """
    import dist_moe

    weight = torch.ones((2, 128, 256), dtype=torch.bfloat16, device="cuda")
    weight[0, 0, 0] = 2.046875
    weight[1, 0, 0] = 3.5
    expected_factor = weight.abs().amax(dim=(-2, -1)).float() / 2688.0
    assert torch.any(
        torch.reciprocal(torch.reciprocal(expected_factor)) != expected_factor
    )
    row, row_sf, col, col_sf, factor = prepare_weight(weight)
    prepared = dist_moe.prepare_block_scaled_weight(
        weight,
        dist_moe.BlockScaledConfig(format=dist_moe.BlockScaledFormat.NVFP4),
        inference=False,
    )
    torch.testing.assert_close(factor, expected_factor, atol=0, rtol=0)
    torch.testing.assert_close(
        prepared.global_scale_inv, expected_factor, atol=0, rtol=0
    )
    torch.testing.assert_close(
        prepared.global_scale, torch.reciprocal(expected_factor), atol=0, rtol=0
    )
    for actual, expected in zip(
        (
            prepared.fprop_data,
            prepared.fprop_scale,
            prepared.dgrad_data,
            prepared.dgrad_scale,
        ),
        (row, row_sf, col, col_sf),
        strict=True,
    ):
        torch.testing.assert_close(
            actual.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
        )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nvfp4_no_grad_producer_preserves_unallocated_column_slots():
    """A forward-only planner leaves column slots unallocated; never write them."""
    arena = torch.full((256 * 1024,), 165, dtype=torch.uint8, device="cuda")
    offsets = torch.tensor(
        [4096, -1, -1, 65536, -1, -1, -1, 0, 0], dtype=torch.int64, device="cuda"
    )
    splits = torch.tensor([128, 128], dtype=torch.int32, device="cuda")
    ends = splits.cumsum(0, dtype=torch.int32)
    x = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    _quantize(x, splits, ends, arena, offsets, save_columns=False)
    torch.testing.assert_close(arena[:4096], torch.full_like(arena[:4096], 165))


def _training_rank(rank, rendezvous, save_activations, local_experts, use_prepared):
    """Exercise real peers, planner state, CUDA replay, and graph-safe SR changes."""
    import datetime
    import dist_moe
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
        timeout=datetime.timedelta(minutes=3),
    )
    context = None
    try:
        torch.manual_seed(123 + rank)
        hidden_dim = 768 if use_prepared else 256
        intermediate_dim = 256
        policy = dist_moe.BlockScaledConfig(format=dist_moe.BlockScaledFormat.NVFP4)
        context = dist_moe.create_context(
            group=dist.group.WORLD,
            config=dist_moe.Config(
                max_num_local_input_tokens=128,
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                top_k=2,
                num_experts=2 * local_experts,
                max_moe_layers_per_activation_slot=1,
                activation_slot_capacity_factor=1.0 if save_activations else None,
                device_scratch_capacity_factor=2.0,
                block_scaled=policy,
            ),
        )
        x = torch.randn(
            128, hidden_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        w13 = (
            torch.randn(
                local_experts,
                2 * intermediate_dim,
                hidden_dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        ).requires_grad_()
        w2 = (
            torch.randn(
                local_experts,
                hidden_dim,
                intermediate_dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        ).requires_grad_()
        expert_ids = torch.tensor(
            [0, 1, 2 * local_experts - 2, 2 * local_experts - 1], device="cuda"
        )
        route_indices = (
            torch.arange(128, device="cuda")[:, None]
            + torch.arange(2, device="cuda")[None, :]
        ) % expert_ids.numel()
        ids = expert_ids[route_indices]
        scores = torch.full((128, 2), 0.5, device="cuda", requires_grad=True)

        weights = (w13, w2)
        if use_prepared:
            weights = tuple(
                dist_moe.prepare_block_scaled_weight(weight, policy, inference=False)
                for weight in weights
            )

        def train(expert_weights=None):
            """Run the public operator and request every supported gradient."""
            if expert_weights is None:
                expert_weights = weights
            y = dist_moe.routed_experts(x, ids, scores, *expert_weights, context)
            return y, torch.autograd.grad(
                y.float().square().mean(), (x, w13, w2, scores)
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if use_prepared:
                rng = torch.cuda.get_rng_state()
                native_y, native_grads = train((w13, w2))
                torch.cuda.set_rng_state(rng)
                prepared_y, prepared_grads = train()
                for actual, expected in zip(
                    (prepared_y, *prepared_grads),
                    (native_y, *native_grads),
                    strict=True,
                ):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            for _ in range(3):
                y, grads = train()
        torch.cuda.current_stream().wait_stream(stream)
        for value in (y, *grads):
            assert value.isfinite().all()
        reference = y.detach().clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured_y, captured_grads = train()
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured_y, reference, atol=0, rtol=0)
            for value in captured_grads:
                assert value.isfinite().all()
        old_gradient = captured_grads[1].clone()
        graph.replay()
        torch.cuda.synchronize()
        assert not torch.equal(old_gradient, captured_grads[1])
        ids.fill_(0)
        ids[:, 1] = -1
        with torch.no_grad():
            scores[:, 1] = 0
        graph.replay()
        torch.cuda.synchronize()
        for value in (captured_y, *captured_grads):
            assert value.isfinite().all()
        if rank == 1:
            assert torch.count_nonzero(captured_grads[1]) == 0
            assert torch.count_nonzero(captured_grads[2]) == 0
    finally:
        if context is not None:
            context.close()
        dist.destroy_process_group()


@pytest.mark.gpus_needed_2
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
@pytest.mark.parametrize(
    ("save_activations", "local_experts", "use_prepared"),
    [
        (True, 2, False),
        (False, 2, False),
        (True, 65, False),
        (True, 2, True),
        (False, 2, True),
    ],
)
def test_nvfp4_training_two_rank_graph(
    tmp_path, save_activations, local_experts, use_prepared
):
    """Prove real peer execution and SR replay, with saved or recomputed activations.

    Forward is bitwise equal across eager and graph replay. Gradients must be
    finite, SR must change WGRAD between replays, and empty experts must have
    zero weight gradients after routing changes within the same graph.
    The 65-local-expert case routes to the last local expert on the second rank.
    Prepared weights use unequal logical widths and match native BF16 training
    bitwise for output and every gradient at the same Philox state.
    """
    torch.multiprocessing.spawn(
        _training_rank,
        args=(
            str(tmp_path / "rendezvous"),
            save_activations,
            local_experts,
            use_prepared,
        ),
        nprocs=2,
        join=True,
    )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("dim", [256, 8192])
def test_swiglu_reads_planned_inputs_without_staging(backward, dim):
    """Match ordinary SwiGLU bitwise while replay changes input offsets and live rows.

    Poisoned output tails and an immutable arena check write bounds. Forward
    additionally proves a disabled recomputation never dereferences invalid offsets.
    """
    from dist_moe.kernels.triton.swiglu import swiglu_bwd, swiglu_fwd

    capacity = 256
    inputs = [
        torch.randn((capacity, 2 * dim), device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    grads = [
        torch.randn((capacity, dim), device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    arena = torch.cat([t.view(torch.uint8).flatten() for t in inputs + grads])
    original_arena = arena.clone()
    xy_bytes = inputs[0].numel() * 2
    dz_bytes = grads[0].numel() * 2
    offsets = torch.tensor([0, 2 * xy_bytes], device="cuda", dtype=torch.int64)
    live = torch.tensor([128], device="cuda", dtype=torch.int32)
    condition = torch.ones(1, device="cuda", dtype=torch.int32)
    out = torch.full(
        (capacity, (2 if backward else 1) * dim),
        17.0,
        device="cuda",
        dtype=torch.bfloat16,
    )

    def run():
        """Launch the input-buffer mode without moving any BF16 input data."""
        kwargs = dict(
            activation_buffer=arena,
            output_in_activation_buffer=False,
            feature_dim=dim,
            dtype=torch.bfloat16,
            num_recv_tokens=live,
        )
        if backward:
            return swiglu_bwd(offsets[1:], offsets[:1], dxy=out, **kwargs)
        return swiglu_fwd(offsets[:1], z=out, conditional_execution=condition, **kwargs)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for index, count in [(0, 128), (1, 256), (1, 0)]:
        offsets.copy_(
            torch.tensor(
                [index * xy_bytes, 2 * xy_bytes + index * dz_bytes],
                device="cuda",
                dtype=torch.int64,
            )
        )
        live.fill_(count)
        out.fill_(17.0)
        graph.replay()
        reference = (
            swiglu_bwd(grads[index], inputs[index])
            if backward
            else swiglu_fwd(inputs[index])
        )
        torch.testing.assert_close(out[:count], reference[:count], atol=0, rtol=0)
        torch.testing.assert_close(
            out[count:], torch.full_like(out[count:], 17.0), atol=0, rtol=0
        )
    if not backward:
        offsets.fill_(-1)
        live.fill_(128)
        condition.zero_()
        out.fill_(17.0)
        graph.replay()
        torch.testing.assert_close(out, torch.full_like(out, 17.0), atol=0, rtol=0)
    torch.testing.assert_close(arena, original_arena, atol=0, rtol=0)


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expert_metadata_refreshes_offsets_and_amax_on_replay():
    """Check exact expert ends and zero amax accumulators after routing changes."""
    splits = torch.tensor([128, 0, 256], device="cuda", dtype=torch.int32)
    arena = torch.zeros(262144, device="cuda", dtype=torch.uint8)
    offsets = torch.tensor(
        [0, -1, 65536, 32768, -1, -1, -1, -1, -1],
        device="cuda",
        dtype=torch.int64,
    )
    row = arena[: 384 * 64].view(torch.float4_e2m1fn_x2).view(384, 64)
    sf = arena[: 384 * 8].view(torch.float8_e4m3fn)
    factors = torch.ones_like(splits, dtype=torch.float32)
    weight, weight_sf, _, _, weight_factors = prepare_weight(
        torch.ones((3, 128, 128), device="cuda", dtype=torch.bfloat16)
    )
    ends = torch.empty_like(splits)
    col_amax = torch.empty_like(splits, dtype=torch.float32)
    row_amax = torch.empty_like(col_amax)

    def run():
        _, setup, gemm = _prepare_gemm(
            row,
            sf,
            factors,
            weight,
            weight_sf,
            weight_factors,
            splits,
            arena,
            offsets,
            nvfp4_metadata=(ends, col_amax, row_amax),
        )
        setup()
        gemm()

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for counts in ([128, 0, 256], [0, 384, 0]):
        splits.copy_(torch.tensor(counts, device="cuda", dtype=torch.int32))
        col_amax.fill_(19.0)
        row_amax.fill_(23.0)
        graph.replay()
        torch.testing.assert_close(
            ends, splits.cumsum(0, dtype=torch.int32), atol=0, rtol=0
        )
        torch.testing.assert_close(col_amax, torch.zeros_like(col_amax), atol=0, rtol=0)
        torch.testing.assert_close(row_amax, torch.zeros_like(row_amax), atol=0, rtol=0)


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fast_math", [False, True])
def test_nvfp4_descriptor_setup_swiglu_backward(fast_math):
    """Match the BF16 SwiGLU result and preserve unwritten rows on replay."""
    from dist_moe.kernels.triton.swiglu import swiglu_bwd

    torch.manual_seed(27)
    rows, dim = 384, 256
    arena = torch.zeros(1 << 20, device="cuda", dtype=torch.uint8)
    xy_offset, dz_offset = 1 << 18, 1 << 19
    xy = arena[xy_offset : xy_offset + rows * dim * 4].view(torch.bfloat16)
    dz = arena[dz_offset : dz_offset + rows * dim * 2].view(torch.bfloat16)
    xy = xy.view(rows, 2 * dim).normal_()
    dz = dz.view(rows, dim).normal_()
    offset_table = torch.tensor(
        [-1] * 9 + [0, -1, -1, 1 << 17, -1, dz_offset, xy_offset, -1, -1],
        device="cuda",
        dtype=torch.int64,
    )
    offsets = offset_table[9:]
    row = arena[: rows * dim].view(torch.float4_e2m1fn_x2).view(rows, dim)
    sf = arena[: rows * dim // 8].view(torch.float8_e4m3fn)
    splits = torch.tensor([128, 0, 256], device="cuda", dtype=torch.int32)
    factors = torch.ones_like(splits, dtype=torch.float32)
    _, _, weight, weight_sf, weight_factors = prepare_weight(
        torch.ones((3, 2 * dim, dim), device="cuda", dtype=torch.bfloat16)
    )
    output = torch.empty_like(xy)
    scatter_ptrs = torch.zeros(rows, dtype=torch.int64, device="cuda")

    ends = torch.empty_like(splits)
    col_amax = torch.empty_like(splits, dtype=torch.float32)
    row_amax = torch.empty_like(col_amax)

    def run():
        _, setup, gemm = _prepare_gemm(
            row,
            sf,
            factors,
            weight,
            weight_sf,
            weight_factors,
            splits,
            arena,
            offsets,
            dgrad=True,
            output_row_ptrs=scatter_ptrs,
            nvfp4_metadata=(ends, col_amax, row_amax),
            nvfp4_swiglu_bwd=(output, offsets),
            nvfp4_swiglu_bwd_fast_math=fast_math,
        )
        setup()
        gemm()

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for counts in ([128, 0, 256], [0, 128, 0], [0, 0, 0]):
        splits.copy_(torch.tensor(counts, device="cuda", dtype=torch.int32))
        output.fill_(17)
        graph.replay()
        live = sum(counts)
        if live:
            expected = swiglu_bwd(dz[:live], xy[:live], fast_math=fast_math)
            torch.testing.assert_close(output[:live], expected, atol=0, rtol=0)
        torch.testing.assert_close(
            output[live:], torch.full_like(output[live:], 17), atol=0, rtol=0
        )


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dim", [256, 8192])
@pytest.mark.parametrize("values", ["normal", "wide", "nonfinite"])
@pytest.mark.parametrize("capacity", [512, 8192])
def test_fused_preparation_matches_retained_amax(dim, values, capacity):
    """Require exact BF16 operands and both per-expert amax values after fusion.

    Exercise peer padding, empty/unequal experts and spare capacity, including
    wide exponent ranges and matching nonfinite locations in the retained path.
    """
    from dist_moe.kernels.nvfp4_training.preparation import prepare_amax

    torch.manual_seed(33)
    counts = [0, 128, 0, 256]
    splits = torch.tensor(counts, device="cuda", dtype=torch.int32)
    ends = splits.cumsum(0, dtype=torch.int32)
    col = torch.zeros_like(splits, dtype=torch.float32)
    row = torch.zeros_like(col)
    xy = torch.randn((capacity, 2 * dim), device="cuda", dtype=torch.bfloat16)
    if values == "wide":
        xy *= torch.exp2(torch.randint(-40, 41, xy.shape, device="cuda").float()).to(
            torch.bfloat16
        )
    elif values == "nonfinite":
        xy[0, 0] = float("nan")
        xy[32, 64] = float("inf")
        xy[256, 128] = -float("inf")
    source = xy[:, :dim].contiguous()
    pointers = (
        source.data_ptr()
        + torch.arange(capacity, device="cuda", dtype=torch.int64) * dim * 2
    )
    pointers[17] = 0
    reference = source.clone()
    reference[17].zero_()
    out = prepare_amax(
        capacity, dim, ends, pointers=pointers, col_amax=col, row_amax=row
    )
    expected_col, expected_row = _cutedsl_group_rht_amax_impl(
        reference, ends, len(counts)
    )
    torch.testing.assert_close(
        out[: sum(counts)], reference[: sum(counts)], atol=0, rtol=0, equal_nan=True
    )
    torch.testing.assert_close(col, expected_col, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(row, expected_row, atol=0, rtol=0, equal_nan=True)


@pytest.mark.gpus_needed_1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("token_blocks", [1, 8])
def test_fused_preparation_preserves_unwritten_storage(disabled, token_blocks):
    """Prove fused producers leave output tails/input storage intact during replay.

    A false predicate must return before touching peer data or output storage.
    An empty replay must preserve the entire output and both amax arrays.
    """
    from dist_moe.kernels.nvfp4_training.preparation import _prepare_amax
    from dist_moe.kernels.nvfp4_training.primitives import (
        _get_rht_buffer,
        DEFAULT_SIGN_VECTOR,
    )

    capacity, dim = 256, 256
    width = dim
    out = torch.full((capacity + 2, width), 17.0, device="cuda", dtype=torch.bfloat16)
    xy = torch.randn((capacity, 2 * dim), device="cuda", dtype=torch.bfloat16)
    before = xy.clone()
    pointers = (
        xy.data_ptr()
        + torch.arange(capacity, device="cuda", dtype=torch.int64) * (2 * dim) * 2
    )
    if disabled:
        pointers.fill_(1)  # Invalid peer addresses must never be dereferenced.
    ends = torch.tensor([128], device="cuda", dtype=torch.int32)
    cond = torch.tensor([0 if disabled else 1], device="cuda", dtype=torch.int32)
    row = torch.zeros(1, device="cuda", dtype=torch.float32)
    col = torch.zeros_like(row)
    rht = _get_rht_buffer(DEFAULT_SIGN_VECTOR, torch.cuda.current_device())

    def run():
        """Use caller-owned sentinels around the live producer output."""
        _prepare_amax[(capacity // (16 * token_blocks), dim // 128)](
            out[1:-1],
            row,
            col,
            ends,
            pointers,
            cond,
            rht,
            dim,
            1,
            128,
            token_blocks,
            num_warps=4,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(17.0)
    row.zero_()
    col.zero_()
    graph.replay()
    untouched = torch.ones_like(out, dtype=torch.bool)
    if not disabled:
        untouched[1:129] = False
    torch.testing.assert_close(
        out[untouched], torch.full_like(out[untouched], 17.0), atol=0, rtol=0
    )
    torch.testing.assert_close(xy, before, atol=0, rtol=0)
    ends.zero_()
    out.fill_(17.0)
    row.fill_(19.0)
    col.fill_(23.0)
    graph.replay()
    torch.testing.assert_close(out, torch.full_like(out, 17.0), atol=0, rtol=0)
    torch.testing.assert_close(row, torch.full_like(row, 19.0), atol=0, rtol=0)
    torch.testing.assert_close(col, torch.full_like(col, 23.0), atol=0, rtol=0)
