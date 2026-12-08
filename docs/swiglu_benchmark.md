# Matched activation benchmark

`benchmarks/swiglu.py` compares plain, clamped, and SiTU-GLU with the same
local token count, global expert count, widths, routing, scores, gradient
dtype, and memory policy. Run each group size on a real NVLink-connected
allocation; FakePG validates metadata but does not measure communication or
predict throughput.

```bash
for ranks in 1 2 4; do
  for pipeline in bf16 staged mega; do
    python -m torch.distributed.run --standalone --nproc-per-node="$ranks" \
      benchmarks/swiglu.py --mode graph --pipeline "$pipeline" \
      --output "results/${pipeline}-${ranks}.json" \
      --trace-dir "results/traces-${pipeline}-${ranks}"
  done
done
```

Defaults are 128 tokens per rank, hidden width 3584, intermediate width 3072,
eight global experts, and top-k two. Balanced cyclic routing uses unique
expert IDs and uniform scores; every expert receives the same number of routes,
so the group size times tokens times top-k must be a multiple of the expert
count (8 tokens per rank at EP 4, 128 experts and top-8 qualify). Each layer
has one activation slot, full-save
capacity factor 1.0, device scratch factor 1.0, no VMM, and BF16 WGRAD. The
training call includes forward, DGRAD, WGRAD, planner rewind, and any dynamic
weight preparation. It excludes optimizer, FSDP, and model/framework overhead.
For lifecycle details, see [BF16 execution](bf16_execution.md).
`--pipeline mega --format nvfp4 --weight-only` trains with W4A16 weights:
the call fake-quantizes the BF16 weights to NVFP4 and back, as part of the
timed call, and runs the BF16 kernels.
MXFP8 defaults to `fast_math=False`; `--fast-math` explicitly selects the
approximate independent sigmoid for staged or Mega comparisons. Use the same
flag for all three activations and both source revisions. SiTU-GLU tanhs
remain precise, and a gate bound of four shares the tanh under either flag. For
fused-pipeline contracts, see [MXFP8 execution](mxfp8_execution.md).

Ten warmup calls precede compilation-free measurement. Graph mode additionally
warms a separate stream, captures a complete training call, and requires exact
eager/replay output and gradient parity. Each of five measurement windows
contains twenty calls. CUDA-event and wall-clock latencies are reduced by
maximum rank per window; throughput uses the median wall latency. Synchronize
only at warmup, capture, window, or profile boundaries, never inside a layer.
Compare baseline and modified source with the same driver and dependencies.

Profiling is outside the timed windows and selects rank zero only. JSON lists
all CUDA kernel names, counts, and total durations. BF16 activation kernels
contain `_triton_swiglu` in their names. Report fused-kernel durations as whole
kernels, not isolated activation-math time. Profiling can skew peer waiting;
the unprofiled windows, not the trace, determine throughput. Record GPU model,
SM count, interconnect/topology, software versions, and both source revisions
alongside the results.

<a id="inference"></a>
## Inference

`--inference` times forward-only calls of an inference context
(`Config(inference=True)`, no activation slots, the same scratch factor).
Weights are prepared once, outside the timed calls: BF16 in the block-major
layout (W13 interleaved when `should_fuse_bf16_swiglu` says it pays), and
block-scaled weights by `prepare_block_scaled_weight(..., inference=True)`
with W13 interleaved for Mega. `--format nvfp4` selects NVFP4, which is
inference-only except with `--weight-only`, and `--weight-only` its W4A16
Mega path, which runs plain SwiGLU only at inference; `--activation all`
keeps the activations the selected path supports.

```bash
for variant in "--pipeline bf16" "--pipeline mega" \
    "--pipeline mega --format nvfp4" \
    "--pipeline mega --format nvfp4 --weight-only"; do
  python -m torch.distributed.run --standalone --nproc-per-node=4 \
    benchmarks/swiglu.py --inference --activation swiglu --layers 16 $variant
done
```

`--layers N` gives each of N back-to-back calls its own weights; every call
reads the same tokens. Choose N so that N layers' local weights
(`weight_bytes_per_layer_local`) exceed the L2 cache: one layer called
repeatedly keeps small weights L2-resident and favors the smallest format.
`median_cuda_ms_per_layer` divides the step by N, and
`tokens_per_second_per_gpu` counts tokens per layer. Graph mode checks that the
replayed output matches the eager output exactly.

Metadata-only preflight can run without a real collective group:

```bash
python benchmarks/swiglu.py --fake-ep-size 4 --output results/preflight-4.json
```

One CUDA device constructs each fake rank's local context; forward/backward
FakeTensor propagation validates metadata and memory planning without running
the expert kernels. Its `timing` field is intentionally null.
