# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A single checked CTA for short, direct-wire expert inputs."""

import triton
import triton.language as tl

from .comm_utils import get_flat_tid
from .dist_dispatch_routing_kernel import (
    _check_peer_token_counts,
    _device_trap_if,
)


@triton.jit
def _expert_count(packed, expert, BITS: tl.constexpr):
    """Extract one unsigned expert-count field from a packed 64-bit prefix."""
    return ((packed >> (expert * BITS)) & ((1 << BITS) - 1)).to(tl.int32)


@triton.jit
def _checked_direct_expert_rows(
    routing,
    dispatch,
    combine,
    sizes,
    recv,
    edges,
    gather,
    scatter,
    codes,
    owners,
    atoms,
    rank: tl.constexpr,
    tokens: tl.constexpr,
    topk: tl.constexpr,
    local: tl.constexpr,
    header_bytes: tl.constexpr,
    wire_stride: tl.constexpr,
    out_stride: tl.constexpr,
    capacity: tl.constexpr,
    rows: tl.constexpr,
    atom_count: tl.constexpr,
    BLOCK: tl.constexpr,
    BITS: tl.constexpr,
    CHECK_CAPACITY: tl.constexpr,
    STATUS_ASM: tl.constexpr,
    PAD_ROWS: tl.constexpr = 128,
    peer_words=None,
    sorted_words=None,
    COPY_WORDS: tl.constexpr = 128,
    COPY_SLOTS: tl.constexpr = 1,
):
    """Validate both headers and the receive extent before writing any route result."""
    tl.static_assert(BITS * local <= 63 and BLOCK < (1 << BITS))
    tl.static_assert(PAD_ROWS == 1 or PAD_ROWS == 128)
    slots: tl.constexpr = tokens * topk
    if not _check_peer_token_counts(routing, tokens, 2, 2):
        return
    if peer_words is not None:
        tl.static_assert(PAD_ROWS == 1 and wire_stride % 8 == 0)
        cta = tl.program_id(0)
        if cta != 0:
            # The peer published the requested number of rows. Only private
            # planner scratch is written by these CTAs; CTA zero owns every
            # routing-table store and its capacity check.
            word = (cta - 1) * BLOCK + tl.arange(0, BLOCK)
            live_word = word < tokens * (wire_stride // 8)
            remote = tl.load(dispatch + 1 - rank).to(tl.pointer_type(tl.int64))
            value = tl.load(remote + word, mask=live_word, other=0)
            tl.store(peer_words + word, value, mask=live_word)
            return

    lane = tl.arange(0, BLOCK)
    peer = lane // slots
    take = lane < 2 * slots
    base = tl.load(routing + peer, mask=take, other=0)
    token_slot = lane % slots
    ids = tl.load(
        (base + header_bytes).to(tl.pointer_type(tl.int16)) + token_slot,
        mask=take,
        other=-1,
    ).to(tl.int32)
    digit = ids - rank * local
    mine = (digit >= 0) & (digit < local)
    if sorted_words is not None:
        tl.static_assert(PAD_ROWS == 1 and peer_words is None and wire_stride % 8 == 0)
        tl.static_assert(CHECK_CAPACITY or capacity >= 2 * slots)
        cta = tl.program_id(0)
        if cta != 0:
            # The table CTA reports an overflow. Independent data CTAs also
            # check the receive extent before touching either payload.
            if CHECK_CAPACITY:
                if tl.sum(mine.to(tl.int32), 0) > capacity:
                    return
            words: tl.constexpr = wire_stride // 8
            tiles: tl.constexpr = triton.cdiv(words, COPY_WORDS)
            tl.static_assert(COPY_SLOTS == 1 or COPY_SLOTS == topk)
            if COPY_SLOTS == 1:
                src_slot = (cta - 1) // tiles
                my_digit = tl.sum(tl.where(lane == src_slot, digit, 0), 0)
                if (my_digit >= 0) & (my_digit < local):
                    earlier = (digit < my_digit) | (
                        (digit == my_digit) & (lane < src_slot)
                    )
                    position = tl.sum((mine & earlier).to(tl.int32), 0)
                    src_rank = src_slot // slots
                    src_token = (src_slot % slots) // topk
                    source = tl.load(dispatch + src_rank).to(tl.pointer_type(tl.int64))
                    column = (cta - 1) % tiles * COPY_WORDS + tl.arange(0, COPY_WORDS)
                    value = tl.load(
                        source + src_token.to(tl.int64) * words + column,
                        mask=column < words,
                        other=0,
                    )
                    tl.store(
                        sorted_words + position.to(tl.int64) * words + column,
                        value,
                        mask=column < words,
                    )
            else:
                # Each CTA fetches a published token once and fans it out to
                # every local expert slot of that token.
                src_token_global = (cta - 1) // tiles
                src_first = src_token_global * topk
                choice = tl.arange(0, triton.next_power_of_2(topk))
                source_slot = src_first + tl.minimum(choice, topk - 1)
                selected = tl.gather(digit, source_slot, 0)
                owned = (choice < topk) & (selected >= 0) & (selected < local)
                if tl.sum(owned.to(tl.int32), 0) != 0:
                    src_rank = src_token_global // tokens
                    src_token = src_token_global % tokens
                    source = tl.load(dispatch + src_rank).to(tl.pointer_type(tl.int64))
                    column = (cta - 1) % tiles * COPY_WORDS + tl.arange(0, COPY_WORDS)
                    value = tl.load(
                        source + src_token.to(tl.int64) * words + column,
                        mask=column < words,
                        other=0,
                    )
                    lower = digit[None, :] < selected[:, None]
                    earlier = (digit[None, :] == selected[:, None]) & (
                        lane[None, :] < source_slot[:, None]
                    )
                    position = tl.sum(
                        (mine[None, :] & (lower | earlier)).to(tl.int32), 1
                    )
                    tl.store(
                        sorted_words
                        + position[:, None].to(tl.int64) * words
                        + column[None, :],
                        value[None, :],
                        mask=owned[:, None] & (column[None, :] < words),
                    )
            return
    own = tl.minimum(tl.maximum(digit, 0), local - 1)
    digits = mine.to(tl.int64) << (own * BITS)
    local_counts = tl.sum(digits, 0)
    expert = tl.arange(0, triton.next_power_of_2(local))
    bounded_expert = tl.minimum(expert, local - 1)
    count = tl.where(
        expert < local, _expert_count(local_counts, bounded_expert, BITS), 0
    )
    padded = tl.cdiv(count, PAD_ROWS) * PAD_ROWS
    required = tl.sum(padded, 0)
    if CHECK_CAPACITY:
        _device_trap_if(required > capacity, required, capacity)
        if required > capacity:
            return
    # A repeated expert ID may overflow its fixed slab while the sum fits.
    # Preserve the registered router's CUDA assertion for that input.
    # The topology bound assumes distinct experts per token. Keep the total
    # bound as well if supplied duplicate IDs violate that assumption.
    rows_fit = (
        True if PAD_ROWS == 1 else (tl.max(count, 0) <= rows) & (required <= capacity)
    )
    if rows_fit:
        start = tl.cumsum(padded, 0) - padded
        tl.store(sizes + expert, padded, mask=expert < local)
        tl.store(edges, 0)
        tl.store(edges + expert + 1, start + padded, mask=expert < local)
        tl.store(recv + rank, required)

        other_digit = ids - (1 - rank) * local
        other_mine = (other_digit >= 0) & (other_digit < local)
        if PAD_ROWS == 1:
            tl.store(recv + 1 - rank, tl.sum(other_mine.to(tl.int32), 0))
        else:
            other_bits = tl.minimum(tl.maximum(other_digit, 0), local - 1) * BITS
            other_total = tl.sum(other_mine.to(tl.int64) << other_bits, 0)
            other_count = tl.where(
                expert < local, _expert_count(other_total, bounded_expert, BITS), 0
            )
            tl.store(recv + 1 - rank, tl.sum(tl.cdiv(other_count, 128) * 128, 0))

        prefix = tl.cumsum(digits, 0)
        index = _expert_count(prefix, own, BITS) - 1
        position = tl.gather(start, own, 0) + index
        source = tl.load(dispatch + peer, mask=mine, other=0)
        if peer_words is not None:
            source = tl.where(peer == rank, source, peer_words.to(tl.int64))
        destination = tl.load(combine + peer, mask=mine, other=0)
        tl.store(
            gather + position,
            source + (token_slot // topk).to(tl.int64) * wire_stride,
            mask=mine,
        )
        tl.store(
            scatter + position,
            destination + token_slot.to(tl.int64) * out_stride,
            mask=mine,
        )
        if codes is not None:
            tag = own * rows + index
            tl.store(codes + tag, lane, mask=mine)
            tl.store(owners + lane, tl.where(mine, tag, -1), mask=lane < 2 * slots)

        if PAD_ROWS == 1 and codes is not None:
            cell = tl.arange(0, triton.next_power_of_2(local * rows))
            which = tl.minimum(cell // rows, local - 1)
            n = _expert_count(local_counts, which, BITS)
            tl.store(codes + cell, -1, mask=(cell < local * rows) & (cell % rows >= n))

        if PAD_ROWS == 128:
            # Each expert clears at most 127 padded addresses. The caller's unused
            # pointer capacity beyond its last padded prefix stays untouched.
            pad_expert = tl.minimum(lane // 128, local - 1)
            n = _expert_count(local_counts, pad_expert, BITS)
            off = lane % 128
            hole = tl.gather(start, pad_expert, 0) + n + off
            clear = (lane < local * 128) & (off < tl.cdiv(n, 128) * 128 - n)
            tl.store(gather + hole, 0, mask=clear)
            tl.store(scatter + hole, 0, mask=clear)

            for step in tl.static_range(tl.cdiv(local * rows, BLOCK)):
                cell = lane + step * BLOCK
                which = tl.minimum(cell // rows, local - 1)
                n = _expert_count(local_counts, which, BITS)
                tl.store(
                    codes + cell, -1, mask=(cell < local * rows) & (cell % rows >= n)
                )

            atom = tl.arange(0, triton.next_power_of_2(atom_count))
            offset = atom * 128
            before = tl.full((), 0, tl.int32)
            physical = tl.full((triton.next_power_of_2(atom_count),), -1, tl.int32)
            for e in tl.static_range(local):
                n = _expert_count(local_counts, e, BITS)
                end = before + tl.cdiv(n, 128) * 128
                physical = tl.where(
                    (before <= offset) & (offset < end),
                    e * rows + offset - before,
                    physical,
                )
                before = end
            tl.store(atoms + atom, physical, mask=atom < atom_count)
    else:
        tl.inline_asm_elementwise(
            STATUS_ASM,
            "=r,r,r,~{memory}",
            [rows_fit.to(tl.int32), get_flat_tid()],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
