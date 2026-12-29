# NVFP4 Execution

This guide follows one NVFP4 Dist-MoE invocation from weight preparation to
the returned BF16 output. For the numeric format, scale swizzle, and warp-level
MMA design, see [`nvfp4_kernel_design.md`](nvfp4_kernel_design.md).

The inference path uses forward propagation (**FPROP**) only. A staged training
prototype also implements input gradients (**DGRAD**) and weight gradients
(**WGRAD**) as described below. The remainder of this guide describes inference.

<a id="training-prototype"></a>
## Training prototype

Use `Config(inference=False)` (the default) with
`BlockScaledConfig(format=BlockScaledFormat.NVFP4, pipeline="staged")` and
ordinary BF16 weights. The existing `examples/mxfp8_training.py` call structure
applies with the format changed to NVFP4. Prepared training weights are also
available using `prepare_block_scaled_weight(..., inference=False)`; callers
must reprepare after weight updates. Inference-prepared weights lack DGRAD
operands and cannot be used for training.

The numerical recipe is ported from TorchAO commit
`82c6889c4a33041a7023467746b6a91da3e691d1`:

- per-expert activation and post-RHT amax reductions;
- nearest-rounded raw row operands for forward, and RHT column operands saved
  for WGRAD;
- nearest-rounded 16x16 weight quantization with both packed orientations;
- stochastic rounding of raw-row and RHT-column output gradients; and
- the fixed default 16-element sign vector from the source implementation.

Stochastic rounding uses Philox key 0 for columns, key 1 for rows, and fresh
32-bit offsets drawn from the default CUDA generator. The grouped quantizer
reads the offsets directly and supplies the keys. CUDA graph replay advances
those offsets. Dist_moe supplies the FP4 CuTe kernels and their runtime.

The training weight quantizer emits the direct `amax / 2688` FP32
dequantization factor alongside both packed orientations. When both W13 and W2
are native BF16 tensors, one launch scans both weights into disjoint partial
maxima. Compatible weights share one packing launch. Each CTA selects a
weight, reduces its partial maxima in shared memory, and packs tiles using
that weight's descriptors. Prepared weights
retain that factor. `global_scale` stores its rounded reciprocal
for inspection; computing another reciprocal can differ by one ulp and must not
replace the retained factor. Inference preparation instead constructs
`global_scale_inv` directly from its quantization global scale.

The staged producers publish BF16 dispatch rows. A fused Triton gather reads
peers, writes the temporary BF16 quantizer input, and computes both per-expert
raw and post-RHT amax values in the same input pass. Null peer pointers produce
zeros in valid padding. The RHT uses the retained BF16 sign matrix, FP32 dot
accumulation, and BF16 rounding before amax. NaNs propagate through reductions
and unsigned atomic max, matching the retained CuTe amax path. Small capacities
use 16-token CTAs; capacities of at least 8192 rows amortize MMA setup and atomic
reductions over 128-token expert-aligned CTAs. Expert row boundaries remain
128-aligned in either schedule.

SwiGLU reads its forward input and both backward inputs directly from
GPU-selected planner offsets. W13 DGRAD launches SwiGLU backward in the same
grid as descriptor setup. The SwiGLU CTAs use the original expert counts and
write BF16 gradients for the subsequent CuTe amax and quantization passes.
Both preparation paths retain the full-expert amax dependency before
quantization.

GEMM descriptor setup runs before amax and also writes expert end offsets and
zeros both amax accumulators. RHT quantization writes the FP32 factors along
with the packed GPU-planned row and retained column bundles. FPROP and DGRAD
read one FP32 activation factor per expert in the GEMM epilogue.
For combine FPROP/DGRAD, GEMM epilogues scatter their already-converted BF16
shared-memory tiles directly through peer row pointers, skipping null pointers.
Descriptor setup derives the missing local output from the peer-scatter mode.
The epilogue gathers logical feature vectors independently of shared-memory
layout; no local GEMM output write or standalone scatter kernel is needed.
The existing peer publication barrier still orders consumption of these writes.
When recomputation is disabled, preparation, SwiGLU, quantization, and GEMM
check the device flag before consuming their operands. The kernels use the
original expert counts and offsets when recomputation is enabled. The planner
retains column operands and their per-expert FP32 factors, or conditionally
rebuilds them during backward.

TorchAO concatenates independently swizzled expert column-scale buffers;
dist_moe WGRAD uses a whole-matrix swizzle with K-direction expert prefixes.
The planned quantizer specialization emits that layout directly in its stores,
with packed FP4 feature strides based on live received tokens. The standalone
quantizer retains its original output layout for numerical reference. Returned
planned-path tensors are descriptor-only arena views; GEMM consumers resolve
their actual GPU offsets. WGRAD descriptor setup multiplies the two retained
FP32 factors per expert. The GEMM epilogue applies the product before output
conversion.

Initial scope is plain SwiGLU, automatic GEMM configurations,
hidden/intermediate dimensions divisible by 256, hidden dimension at
most 16384, and intermediate dimension at most 8192. Mega training, VMM training,
and caller-supplied kernel overrides are rejected.

Validation includes native scaled-grouped-GEMM comparisons for forward, DGRAD
and WGRAD with nearest/stochastic rounding, unequal and empty expert sizes,
and unused allocation capacity. Direct stores are checked byte-for-byte against
the standalone quantizer, with canaries protecting unwritten storage and
unallocated column slots. Real two-rank tests cover both saved and
recomputed activations, forward/backward, CUDA graph replay, advancing
stochastic rounding, and routing changes that empty a rank. Existing NVFP4
inference and MXFP8 staged/Mega training regressions are also exercised.

Larger two-rank runs use four total experts, top-2 routing, and hidden and
intermediate dimensions of 8192 with 1024 and 8192 tokens per rank. They check
exact eager/replay forward agreement, finite gradients, and advancing stochastic
rounding. Initial CUDA-graph timings cover the complete distributed expert
forward/backward, excluding the optimizer, and include the prototype's separate
preparation passes. They are a baseline, not evidence of a speedup over BF16 or
MXFP8. Training convergence remains unvalidated.

Run the focused tests on a supported two-GPU worker:

```bash
python -m pytest -q tests/test_nvfp4_training.py
```


## Outline

- [Public contract](#public-contract)
- [Reuse the two-rank example](#reuse-the-two-rank-example)
- [Prepare weights](#prepare-weights)
- [Plan context memory](#plan-context-memory)
- [Follow the forward pass](#follow-the-forward-pass)
- [Understand the packed dispatch row](#understand-the-packed-dispatch-row)
- [Choose staged or Mega](#choose-staged-or-mega)
- [Capture and replay CUDA graphs](#capture-and-replay-cuda-graphs)
- [Understand failure boundaries](#understand-failure-boundaries)

<a id="public-contract"></a>
## Public contract

NVFP4 inference uses an inference-only context. Expert ID `-1` marks an inactive route: it is
absent from communication and expert kernels, and final reduction masks the
unwritten combine slot so an all-padding token produces an exact zero output
row. The following fragment assumes the imports,
tensor names, dimensions, device, and expert-parallel group from the README
quickstart:

```python
policy = dist_moe.BlockScaledConfig(
    format=dist_moe.BlockScaledFormat.NVFP4,
    pipeline="staged",  # or "mega"
)
config = dist_moe.Config(
    max_num_local_input_tokens=T,
    hidden_dim=D,
    intermediate_dim=F,
    top_k=K,
    num_experts=E,
    max_moe_layers_per_activation_slot=1,
    num_activation_slots=0,
    block_scaled=policy,
    inference=True,
)
context = dist_moe.create_context(group=ep_group, config=config)
prepared_w13 = dist_moe.prepare_block_scaled_weight(
    w13_E2FD.flatten(1, 2), policy, inference=True
)
prepared_w2 = dist_moe.prepare_block_scaled_weight(w2_EDF, policy, inference=True)
y_TD = dist_moe.routed_experts(
    x_TD,
    topk_expert_ids_TK,
    topk_scores_TK,
    prepared_w13,
    prepared_w2,
    context,
)
```

`D` and `F` must satisfy the NVFP4 alignment and maximum-dimension checks.
Autograd is rejected. Weights must be prepared before execution, and prepared
weights remain caller-owned for repeated eager calls or CUDA-graph replay.
Unlike MXFP8 evaluation, wrapping a training context in `torch.no_grad()` does
not enable NVFP4: the format requires the static inference context because its
routing, packed dispatch, weight contract, and memory layout are
inference-specialized.

Staged inference retains the asynchronous source's 128-row routing and launch
selection. Compact automatic decode tuning applies to the matched Mega
operand layout, not to staged offset-backed scratch.

<a id="reuse-the-two-rank-example"></a>
## Reuse the two-rank example

Use the same routing assignment as the
[BF16 running example](bf16_execution.md#running-example): rank 0 owns `E0`
and `E1` and computes `E0[A,C], E1[B,D]`. Unlike training, each source rank
quantizes its tokens before publishing them:

```text
rank 0: BF16 A, B -> packed NVFP4 rows A, B in rank 0 dispatch HBM
rank 1: BF16 C, D -> packed NVFP4 rows C, D in rank 1 dispatch HBM

rank 0 gathers packed A, C for E0 and packed B, D for E1
  -> W13 -> SwiGLU -> W2
  -> BF16 route outputs scattered to the owners of A, B, C, and D
  -> rank 0 reduces the two route outputs for A and B
```

There is no saved-state or reverse flow. The packed dispatch rows and local
scratch may be overwritten after the invocation; only the returned BF16 token
outputs and caller-owned prepared weights survive.

<a id="prepare-weights"></a>
## Prepare weights

`dist_moe.prepare_block_scaled_weight()` calls `_prepare_nvfp4_weight_operands()` for
each grouped expert weight:

1. `nvfp4_weight_global_scale()` computes one FP32 global scale per expert.
2. `expand_global_scale_for_rows()` creates the row-oriented scale input used
   by the quantizer.
3. `quantize_block_scaled()` writes packed E2M1 qdata and CUBLAS-blocked E4M3
   block scales.
4. The reciprocal expert scale is computed once and retained because the CuTe
   GEMM consumes the inverse form directly.

The resulting `dist_moe.PreparedWeight` owns:

| Field | Shape and dtype | Purpose |
| --- | --- | --- |
| `source` | grouped BF16 metadata | Logical weight identity; readable storage is not required and no WGRAD is produced. |
| `fprop_data` | packed FP4, two values per byte | Tensor-core FPROP operand. |
| `fprop_scale` | CUBLAS-blocked E4M3 | Per-16-value FPROP scales in the kernel-native swizzle. |
| `global_scale` | FP32 `[E_local]` | Per-expert quantization scale retained for inspection and ownership. |
| `global_scale_inv` | FP32 `[E_local]` | Reciprocal consumed directly by FPROP kernels. |
| `dgrad_data`, `dgrad_scale` | `None` | NVFP4 has no backward path. |

Preparation is outside `dist_moe.routed_experts()`. Reusing the prepared object therefore
does not requantize weights during each invocation or CUDA-graph replay.
Non-strict `make_fx` captures the same registered block-scaled forward without
introducing autograd state.

Planning uses the context's logical dimensions. Packed W2 has physical shape
`[E_local, D, F/2]`, but its logical intermediate dimension remains `F`; packing
must not change routing capacity, scratch sizing or automatic kernel selection.

For supported Mega inference, `fuse_swiglu=True` prepares W13 in adjacent gate/up groups
of eight. Quantization happens before that rearrangement, so each canonical
16-value scale group is preserved. Qdata and natural scale rows are rearranged
together, then the scales are converted to blocked storage. W2 is never
interleaved. The default remains concatenated for both pipelines; interleaved
preparation is rejected for staged execution and training. Preparation itself
is a registered operation with metadata-only FakeTensor outputs.
Offset-backed G8 execution has additional source admission limits; preparation
does not promise that every VMM-configured Mega shape can consume this layout.
It requires the high-throughput producer topology: the padded allocation row
bound must be at least `16 * num_sms`, and `(D, F)` must differ from
`(4096, 4096)`. Compact decode, explicit scheduler relay, and activation rings
are excluded with offsets. A shape selecting the narrow topology is rejected
before launch instead of receiving a separate mapping or static workaround.

<a id="plan-context-memory"></a>
## Plan context memory

`dist_moe.create_context()` derives the NVFP4 planner geometry from the public format:

- one byte stores two FP4 activation values;
- one E4M3 block scale covers 16 logical values;
- each packed activation row also stores one FP32 inverse global scale;
- row storage is padded to the dispatch alignment required by peer loads.

Inference uses `num_activation_slots=0`. The activation slot is therefore
empty and scratch is reusable. With VMM disabled, scratch is device HBM:
Mega inference binds aligned static views and skips the unused per-call
`get_forward_plan()` launch and received-count clone. The internal source
rules select host or device tensor maps; static views do not force host maps.
Staged inference retains GPU-offset planning.

Every VMM-configured inference context retains the GPU-offset scratch planner
and device tensor maps. One stable virtual allocation is
ordered from low to high addresses as a device-backed prefix, host-backed
overflow, and hot device-backed scratch suffix. Planner offsets address the
same logical bytes regardless of physical backing. The context's VMM
configuration selects this planner-backed execution; operands are not
individually reclassified or separately mapped. The packed row format and
arithmetic are unchanged by that choice.

<a id="follow-the-forward-pass"></a>
## Follow the forward pass

The public call crosses one registered operation. Private Python helpers may
change without changing this contract:

```text
dist_moe.routed_experts()
  -> dist_moe::block_scaled_forward
  -> staged or Mega NVFP4 kernels
```

The forward then executes the following phases.

For the running example, phases 1-3 publish packed `A/B`, discover the peer
rows `C/D`, and build rank 0's `E0[A,C], E1[B,D]` pointer order. Phases 4-5
assign scratch and compute those expert rows. Phase 6 reduces only rank 0's
local token results `A/B`; rank 1 performs the symmetric work for `C/D`.

| Phase | Callable | Reads | Writes | Residency | Saved or recomputed | Synchronization |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `_stage_blockscaled_dispatch` | local BF16 `x_TD` | packed qdata, E4M3 scales, and FP32 inverse row scale | local rank's symmetric dispatch HBM | not saved; inference scratch is reusable after the call | none inside quantization |
| 2 | `_ep_barrier` | dispatch and routing publication state | symmetric-memory signal state | device | no backward state | EP device barrier before peer reads |
| 3 | `dist_dispatch_routing` | global top-k IDs and published row addresses | per-expert counts, gather pointers, scatter pointers | local HBM metadata referring to local or peer HBM | invocation-local only | no CPU synchronization |
| 4 | scratch binding | received-row counts and static model geometry | static views for device-only Mega; GPU offsets for staged or VMM-configured inference | context-owned scratch | no backward state | planner-backed paths run `get_forward_plan`; device-only Mega skips that launch and the unused count clone |
| 5a | staged distributed W13 GEMM | peer packed rows, prepared W13 qdata/scales/global inverse | W13 result and fused activation state at planner offsets | scratch; peer input remains in symmetric HBM | overwritten by the next invocation | kernel-internal producer/consumer ordering |
| 5b | staged fused SwiGLU/W2/combine | staged activation, prepared W2 qdata/scales/global inverse, scatter pointers | combined expert output | local output plus peer symmetric combine stores | no recompute path exists | device barrier before peer combine consumption |
| 5c | Mega fused forward | packed rows, both prepared weights, routing metadata, and static views or VMM scratch offsets | combined expert output | scratch and peer symmetric combine HBM | no backward state or recompute | fixed chunk-pipeline ordering and peer barrier |
| 6 | `_async_forward_postprocess` | combined rows and top-k scores | BF16 `y_TD` | local HBM | returned output only | no host synchronization |

Only one of the staged pair or the Mega launch executes. Both consume the same
prepared row format, routing metadata, and packed symmetric dispatch rows.
Scratch binding follows the context/pipeline contract above; G8 is Mega-only
and remains subject to its source topology and offset restrictions.

<a id="understand-the-packed-dispatch-row"></a>
## Understand the packed dispatch row

Each source token is quantized directly into its rank-local symmetric dispatch
buffer. No BF16 staging copy is published first:

```text
byte 0
  | packed FP4 qdata: D / 2 bytes
  | natural E4M3 block scales: D / 16 bytes
  | FP32 inverse token-global scale: 4 bytes
  | alignment padding to the next 16-byte row boundary
```

Routing gather pointers identify rows in local or peer symmetric HBM. A
consumer GEMM follows the pointer, loads the packed row, and applies its token
and expert global-scale factors during FP32 accumulation. The row remains in
the producing rank's symmetric allocation; it is not copied into a second
peer-owned BF16 tensor.

<a id="choose-staged-or-mega"></a>
## Choose staged or Mega

The staged path separates distributed W13 dispatch from fused
SwiGLU/W2/combine. Its intermediate values live at offsets returned by the
scratch planner and are overwritten by the next invocation after the required
device ordering.

The Mega path pipelines W13, SwiGLU, W2, and combine in one chunked forward
launch. It uses the same arithmetic, prepared weights, peer pointers, and
context-owned scratch but keeps intermediate tiles within the fused pipeline
where possible. Device-only Mega uses static views; VMM-configured Mega keeps
the device-offset plan and device tensor maps. The G8 offset-backed source path
requires its admitted producer topology rather than remapping selected operands
to make an unsupported shape run.

Neither path saves activations, routing snapshots, DGRAD operands, or WGRAD
operands for backward. The returned BF16 output is the only user-visible
result.

<a id="capture-and-replay-cuda-graphs"></a>
## Capture and replay CUDA graphs

The context, prepared weights, input tensors, routing tensors, output tensor,
symmetric buffers, and scratch allocation must retain stable addresses across
capture and replay. Device-side routing and planner-backed offsets can change
values while their tensor shapes and launch topology remain fixed. Device-only
Mega instead reuses static views with its captured automatic descriptor path.
A replay may therefore
use new activations and routing decisions without allocating a new dispatch
row buffer or changing the captured kernel sequence.

<a id="understand-failure-boundaries"></a>
## Understand failure boundaries

Construction or invocation fails before kernel execution when:

- `inference=False` is paired with NVFP4;
- a dimension violates NVFP4 alignment or supported maxima;
- either weight is not a prepared NVFP4 operand;
- required global scales or reciprocal scales are absent or malformed;
- input tokens exceed `max_num_local_input_tokens`; or
- the selected scratch capacity cannot represent the configured receive bound.

These checks prevent an unsupported training path, an incorrectly packed row,
or an undersized scratch plan from reaching the kernels.
