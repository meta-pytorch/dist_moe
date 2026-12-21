# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checked, 128-row-padded routing for block-scaled expert projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
from helion.dist_moe.kernels import (
    helion_mxfp8_batched,
    helion_nvfp4_wire,
    helion_routing_block,
    helion_routing_checked,
    helion_routing_chunks,
)

from .._buffers import (
    _ROUTING_HEADER_SIZE_BYTES,
    _initialize_fake_peer_scatter_output,
    _routing_ids_view,
    _routing_token_count_view,
    is_fake_symmetric_memory,
)
from .._routing_metadata import (
    DistDispatchRoutingOutput,
    _max_received_rows,
    _routing_ptrs_capacity,
)
from ..formats import BlockScaledFormat
from ..kernels._tensor_views import _read_only_kernel_input, _views_overlap
from ..kernels.triton.checked_expert_routing import _checked_direct_expert_rows
from ..kernels.triton.conditional_copy import _validate_routing_publication
from ..kernels.triton.dist_dispatch_routing_kernel import (
    _trap_if_peer_token_counts_differ,
    _triton_check_bounded_routes,
    _triton_check_rank_totals,
)
from . import Gate, launch

if TYPE_CHECKING:
    from .._blockscaled import _BlockscaledConfig, _BlockscaledWeight
    from .._buffers import SymmetricMemoryBuffer, _CommunicationBuffers
    from ..api import Config


@dataclass(frozen=True)
class BlockRoutes(DistDispatchRoutingOutput):
    """Padded expert offsets, peer ownership and compact 128-row atom placements."""

    expert_offsets: torch.Tensor
    route_codes: torch.Tensor
    inverse_owners: torch.Tensor
    atom_rows: torch.Tensor
    peer_copy: torch.Tensor | None
    placement: torch.Tensor
    packed_input: torch.Tensor | None = None


def validate(config: Config, world: int, device: torch.device) -> None:
    """Check the physical peer count, packed expert counts and SM103 launch limits."""
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("Helion block-scaled projection requires SM103")
    experts = config.num_experts // world
    if world not in (1, 2) or not 2 <= experts <= 8:
        raise ValueError(
            "Helion block-scaled projection requires one or two ranks and two to eight local experts"
        )
    rows = (world * config.max_num_local_input_tokens + 127) // 128 * 128
    if (
        max(
            experts * rows * max(config.hidden_dim, 2 * config.intermediate_dim),
            experts * 2 * config.intermediate_dim * config.hidden_dim,
        )
        >= 2**31
    ):
        raise ValueError("Helion block-scaled expert slabs must fit int32 indexing")


def supports_peer_routes(input_format: BlockScaledFormat) -> bool:
    """Return whether this Helion publisher accepts peer routing outputs."""
    publisher = (
        helion_nvfp4_wire._quant_nv_routes_into_wire
        if input_format == BlockScaledFormat.NVFP4
        else helion_mxfp8_batched._quant_mx_route_words
    )
    return "peer_routing" in publisher.signature.parameters


def block_lanes(world: int, tokens: int, topk: int, experts: int) -> int:
    """Return one routing CTA's width, or zero when chunked routing is required."""
    lanes = 1 << (max(world * tokens * topk, 128 * experts) - 1).bit_length()
    return lanes if lanes <= 1024 and lanes.bit_length() * experts <= 63 else 0


def _max_padded_rows(world: int, tokens: int, topk: int, experts: int) -> int:
    """Bound the padded sum using both the total assignments and the per-expert token bound."""
    maximum = _max_received_rows(
        world_size=world, num_tokens=tokens, topk=topk, num_local_experts=experts
    )
    # Each nonempty expert adds at most 127 rows, and the total is a multiple of 128.
    atoms = (maximum + min(experts, maximum) * 127) // 128
    return min(atoms, experts * triton.cdiv(world * tokens, 128)) * 128


def _packed_input_layout(
    input_format: BlockScaledFormat | None,
    slots: int,
    experts: int,
    rows: int,
    capacity: int,
    output_stride: int,
    wire_stride: int,
) -> tuple[int, int] | None:
    """Return the payload and total int32 words per row for a checked packed gather."""
    hidden = output_stride // 2
    if output_stride <= 0 or output_stride % 256 or wire_stride % 16:
        return None
    # Every possible short expert slab fits before its copy CTAs start.
    short = (
        rows == 128 and 0 < slots <= 32 and capacity >= min(experts, 2 * slots) * 128
    )
    if input_format == BlockScaledFormat.MXFP8_E4M3 and short:
        payload = hidden // 4
        fields = payload + hidden // 128
    elif (
        input_format == BlockScaledFormat.NVFP4
        and hidden % 256 == 0
        and (short or (rows == 256 and 0 < slots <= 256))
    ):
        # Wider routes reuse the router's checked packed expert counts.
        payload = hidden // 8
        fields = payload + hidden // 64 + 1
    else:
        return None
    return (payload, fields) if wire_stride >= 4 * fields else None


def may_use_checked_mxfp8_gate(
    world: int, max_tokens: int, topk: int, experts: int, dim: int, capacity: int
) -> bool:
    """Whether the configured route fits the checked classifier and can receive a live expert."""
    # A separate gather can supply W13 even when the router cannot place
    # every possible expert slab itself. One active expert needs one atom.
    return (
        world == 2
        and max_tokens > 0
        and dim > 0
        and dim % 128 == 0
        and capacity >= 128
        and block_lanes(world, max_tokens, topk, experts) > 0
    )


def route(
    ids: torch.Tensor,
    buffers: _CommunicationBuffers,
    group: dist.ProcessGroup,
    experts: int,
    wire_stride: int,
    output_stride: int,
    max_recv_rows: int,
    *,
    gradients: bool = False,
    direct_expert_inputs: bool = False,
    input_format: BlockScaledFormat | None = None,
) -> BlockRoutes:
    """Route published IDs in source-rank/token order and check the receive capacity.

    A direct-wire inference gather can read both peers' published inputs. Its
    route returns symmetric-memory addresses and does not allocate a peer copy.
    """
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    tokens, topk = ids.shape
    slots = tokens * topk
    limit = _routing_ptrs_capacity(
        world_size=world,
        num_tokens=tokens,
        topk=topk,
        num_local_experts=experts,
        m_multiple_of=128,
        max_num_recv_tokens=max_recv_rows,
    )
    check_capacity = limit < _max_padded_rows(world, tokens, topk, experts)
    lanes = block_lanes(world, tokens, topk, experts)
    rows = (min(limit, world * tokens) + 127) // 128 * 128
    atoms = min(experts * rows, limit) // 128
    direct = (
        direct_expert_inputs
        and world == 2
        and lanes > 0
        and atoms > 0
        and not gradients
        and not is_fake_symmetric_memory(buffers.dispatch)
    )
    if world > 1 and not check_capacity and not direct:
        # A capacity proof covers equal-sized peers only. Verify their headers
        # before even the first private snapshot or shared placement write.
        _trap_if_peer_token_counts_differ[(1,)](
            buffers.routing_ptrs,
            tokens,
            world,
            triton.next_power_of_2(world),
            num_warps=1,
        )
    fwd = torch.empty(limit, dtype=torch.int64, device=ids.device)
    scatter = torch.empty_like(fwd)
    bwd = torch.empty_like(fwd) if gradients else None
    arena = fwd.new_empty(experts * rows + 2 * slots + atoms, dtype=torch.int32)
    codes, owners, atom_rows = arena.split((experts * rows, 2 * slots, atoms))
    if world == 1:
        owners[slots:].fill_(-1)
    wire, combine = (
        buffers.dispatch.buffer_ptrs_tensor,
        buffers.combine.buffer_ptrs_tensor,
    )
    peer_copy = None
    packed_input = None
    if direct:
        counts = arena.new_empty(experts)
        recv = arena.new_empty(world)
        edges = fwd.new_empty(experts + 1)
        programs, tile_rows, tile_words = 1, 32, 256
        layout = _packed_input_layout(
            input_format, slots, experts, rows, limit, output_stride, wire_stride
        )
        if layout is not None:
            words, fields = layout
            if input_format == BlockScaledFormat.NVFP4 and rows == 128 and words == 32:
                # One warp covers the packed row. Pad half an expert slab per CTA.
                tile_rows = 64
            tile_words = min(tile_words, triton.next_power_of_2(words))
            packed_input = arena.new_empty(experts * rows * fields)
            programs += (world * tokens + experts * (rows // tile_rows)) * triton.cdiv(
                words, tile_words
            )
        _checked_direct_expert_rows[(programs,)](
            buffers.routing_ptrs,
            wire,
            combine,
            counts,
            recv,
            edges,
            fwd,
            scatter,
            codes,
            owners,
            atom_rows,
            rank,
            tokens,
            topk,
            experts,
            _ROUTING_HEADER_SIZE_BYTES,
            wire_stride,
            output_stride,
            limit,
            rows,
            atoms,
            lanes,
            lanes.bit_length(),
            check_capacity,
            helion_routing_checked._STATUS,
            packed_input=packed_input,
            input_dim=output_stride // 2 if packed_input is not None else 0,
            INPUT_TILE_ROWS=tile_rows,
            INPUT_TILE_WORDS=tile_words,
            NVFP4=packed_input is not None and input_format == BlockScaledFormat.NVFP4,
        )
    elif lanes:
        if check_capacity:
            _triton_check_bounded_routes[(1,)](
                buffers.routing_ptrs,
                rank,
                world,
                tokens,
                topk,
                experts,
                limit,
                _ROUTING_HEADER_SIZE_BYTES,
                triton.next_power_of_2(world),
                lanes,
                True,
                PAD_ROWS=128,
            )
        counts = arena.new_empty(experts)
        recv = arena.new_empty(world)
        edges = fwd.new_empty(experts + 1)
        at = None
        if world == 2 and not gradients:
            peer_copy = fwd.new_empty(tokens * wire_stride // 8)
            at = fwd.new_full((1,), peer_copy.data_ptr())
        launch(
            helion_routing_block.place_block_routes,
            buffers.routing_ptrs,
            wire,
            combine,
            counts,
            recv,
            edges,
            fwd,
            scatter,
            codes,
            owners,
            counts.new_empty(1, dtype=torch.bool),
            rank,
            tokens,
            topk,
            wire_stride,
            output_stride,
            _ROUTING_HEADER_SIZE_BYTES,
            limit,
            rows,
            lanes,
            None if gradients else atom_rows,
            peer_copy,
            at,
            bwd,
        )
    else:
        placement_P = arena[: experts * rows + world * slots]
        if world == 1 and triton.cdiv(slots, 128) == 128:
            # In Helion 1.6.4 a grid of 128 local chunks collides with the
            # 128-lane reduction. Count the published IDs locally instead.
            valid_R = _routing_token_count_view(buffers.routing, rank) == tokens
            local_TK = _routing_ids_view(buffers.routing, rank, ids.shape)
            seen_RS = torch.where(valid_R, local_TK.view(1, slots), -1)
            padded_1S = torch.nn.functional.pad(seen_RS, (0, -slots % 128), value=-1)
            labels_E = torch.arange(experts, device=ids.device)
            totals_CE = (padded_1S.view(-1, 128, 1) == labels_E).sum(
                1, dtype=torch.int32
            )
            placement_P.fill_(-1)
        else:
            seen_RS, totals_CE, valid_R = launch(
                helion_routing_chunks.snapshot_chunks,
                buffers.routing_ptrs,
                tokens,
                topk,
                world * experts,
                _ROUTING_HEADER_SIZE_BYTES,
                placement_P,
            )
        if check_capacity:
            _triton_check_rank_totals[(1,)](
                totals_CE,
                valid_R,
                rank,
                experts,
                limit,
                triton.next_power_of_2(experts),
                CHUNKS=totals_CE.size(0),
                WORLD=world,
                PAD_ROWS=128,
            )
        # The combined layout and placement kernel uses a 64-bit word of
        # per-expert counts. Split layout and placement for wider counts.
        one_word = (world * slots).bit_length() * experts <= 64
        if gradients or not one_word:
            from helion.dist_moe.kernels import (
                helion_mxfp8_batched_training,
            )

            prior, counts, edges, recv, _ = launch(
                helion_routing_chunks.layout_chunks,
                totals_CE,
                valid_R,
                rank,
                limit,
                rows,
                None if gradients else atom_rows,
                True,
            )
            launch(
                helion_mxfp8_batched_training.place_chunks_gradients,
                seen_RS,
                prior,
                edges,
                wire,
                combine,
                fwd,
                scatter,
                # This placement entry writes a gradient pointer for each
                # live row, including when inference only needs fwd and scatter.
                bwd if bwd is not None else torch.empty_like(fwd),
                rank,
                topk,
                wire_stride,
                output_stride,
                limit,
                codes.view(experts, rows),
                owners[: world * slots].view(world, slots),
            )
        else:
            counts, edges, recv, _ = launch(
                helion_routing_chunks.place_chunks_with_layout,
                seen_RS,
                totals_CE,
                valid_R,
                wire,
                combine,
                fwd,
                scatter,
                rank,
                topk,
                wire_stride,
                output_stride,
                limit,
                rows,
                codes,
                owners[: world * slots],
                atom_rows,
            )
    return BlockRoutes(
        counts,
        recv,
        fwd.new_empty(0) if bwd is None else bwd,
        fwd,
        scatter,
        edges,
        codes.view(experts, rows),
        owners.view(2, slots),
        atom_rows,
        peer_copy,
        arena[: codes.numel() + owners.numel()],
        packed_input,
    )


def peer_outputs(
    combine: SymmetricMemoryBuffer, world: int, slots: int, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return two disjoint BF16 destination windows for the peer-scatter kernel."""
    first = combine.view(0, (slots, dim), torch.bfloat16)
    if world == 1 or is_fake_symmetric_memory(combine):
        other = torch.empty_like(first)
        return (first, other) if combine.hdl.rank == 0 else (other, first)
    return first, combine.view(1, (slots, dim), torch.bfloat16)


def inference_rows(
    x_TD: torch.Tensor,
    ids_TK: torch.Tensor,
    w13: _BlockscaledWeight,
    w2: _BlockscaledWeight,
    *,
    group: dist.ProcessGroup,
    buffers: _CommunicationBuffers,
    cfg: _BlockscaledConfig,
    num_experts: int,
    max_recv_rows: int,
    gate: Gate,
    validate_ids: bool,
) -> torch.Tensor:
    """Publish the packed input, run the expert projections, and fence the returned route rows."""
    from .._blockscaled import _ep_barrier, _local_blockscaled_dispatch_view

    if cfg.format == BlockScaledFormat.NVFP4:
        from . import nvfp4 as family

        if not cfg.interleaved_fc13:
            raise ValueError(
                "prepare NVFP4 W13 with fuse_swiglu=True for Helion G8 inference"
            )
    else:
        from . import mxfp8 as family
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    wire = _local_blockscaled_dispatch_view(x_TD, buffers.dispatch, cfg)
    routing = _routing_ids_view(buffers.routing, rank, ids_TK.shape)
    header = _routing_token_count_view(buffers.routing, rank)
    _validate_routing_publication(
        expert_ids=ids_TK,
        routing=routing,
        routing_token_count_1=header,
        device=x_TD.device,
    )
    peer_routes = buffers.peer_routes(ids_TK)
    targets = (wire, routing, header, *(peer_routes or ()))
    if any(
        _views_overlap(out, other)
        for i, out in enumerate(targets)
        for other in (*targets[:i], x_TD, ids_TK)
    ):
        raise ValueError("routing and wire publication require disjoint outputs")
    if wire.const_data_ptr() % 16 or wire.stride(0) % 16:
        raise ValueError(
            "Helion block-scaled dispatch requires 16-byte aligned wire rows"
        )
    # The int32 view also requires an even BF16 offset from the storage base.
    if (
        not x_TD.is_contiguous()
        or x_TD.const_data_ptr() % 16
        or x_TD.storage_offset() % 2
    ):
        x_TD = x_TD.clone(memory_format=torch.contiguous_format)
    elif x_TD.stride(0) != x_TD.size(1):
        # Contiguity ignores singleton strides; the packed word view checks them.
        x_TD = x_TD.view(-1, x_TD.size(1))
    if validate_ids:
        torch._assert_async(
            ((ids_TK >= -1) & (ids_TK < num_experts)).all(),
            "DistMoE expert ID is outside [-1, num_experts)",
        )
    family.publish(
        _read_only_kernel_input(x_TD),
        wire,
        _read_only_kernel_input(ids_TK),
        routing,
        header,
        peer_routes,
    )
    _ep_barrier(buffers.dispatch)
    routes = route(
        ids_TK,
        buffers,
        group,
        num_experts // world,
        wire.stride(0),
        x_TD.size(1) * 2,
        max_recv_rows,
        direct_expert_inputs=True,
        input_format=cfg.format,
    )
    _initialize_fake_peer_scatter_output(buffers.combine)
    destinations = peer_outputs(buffers.combine, world, ids_TK.numel(), x_TD.size(1))
    family.experts(
        w13,
        w2,
        routes,
        *destinations,
        gate,
        interleaved_fc13=cfg.interleaved_fc13,
        factors=cfg.helion_factors,
    )
    _ep_barrier(buffers.combine)
    return buffers.combine.local().view(-1, x_TD.size(1))[: ids_TK.numel()]
