# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Die placement: configuration, layout and split rule, and die-split weights.

The configuration, layout and split-rule tests run on CPU. Execution with
``Config.die_placement`` on a GPU with two dies is covered by the isolated
benchmark's die placement cases, whose numerics are checked against the dense
reference like every other case, and, with host-backed scratch, by
``test_dist_moe_vmm.DiePlacementHostScratchTest``. ``DieSplitWeightGpuTest``
needs a GPU with two dies and checks
``prepare_block_scaled_weight(..., die_split=True)`` directly.
"""

import gc
import unittest

import torch

import dist_moe
import dist_moe.api as api_impl
from dist_moe._activation_buffer_planner_kernel import (
    DIE_CAPACITY_ROWS,
    DIE_ROW_Q_PAIR,
    DIE_SCRATCH_BASE,
    DIE_SCRATCH_TOP,
    DIE_SLOTS,
)
from dist_moe._die_placement import (
    DiePair,
    die_split_layout,
    empty_die_split,
    locality_domain_count,
    MIN_DIE_SPLIT_BYTES,
    plan_die_layout,
)
from dist_moe._vmm import get_active_regions, Location
from dist_moe.kernels.locality import middle_split_group

_GRANULE = 2 << 20


def _config(**overrides) -> dist_moe.Config:
    values = dict(
        max_num_local_input_tokens=4096,
        hidden_dim=4096,
        intermediate_dim=4096,
        top_k=8,
        num_experts=16,
        max_moe_layers_per_activation_slot=1,
        device_scratch_capacity_factor=2.0,
        activation_slot_capacity_factor=2.0,
        block_scaled=dist_moe.BlockScaledConfig(pipeline="staged"),
        die_placement=True,
    )
    values.update(overrides)
    return dist_moe.Config(**values)


def _layout(config: dist_moe.Config, ep_size: int = 4, host_bytes: int = 0):
    plan = api_impl.plan_memory(config, ep_size)
    slots = config.num_activation_slots
    total, scratch = plan.total_device_buffer_bytes, plan.device_scratch_bytes
    slot_bytes = (total - scratch) // slots // 128 * 128
    layout = plan_die_layout(
        api_impl._model_config(config, ep_size=ep_size),
        num_activation_slots=slots,
        activation_slot_bytes=slot_bytes,
        scratch_bytes=total - slots * slot_bytes,
        layers_per_slot=config.max_moe_layers_per_activation_slot,
        granule=_GRANULE,
        host_bytes=host_bytes,
    )
    return layout, total


class DiePlacementConfigTest(unittest.TestCase):
    def test_rejects_unsupported_modes(self) -> None:
        """Placement is staged MXFP8 training only, with or without host scratch.

        Each unsupported combination raises at Config construction, so no
        user can reach an untested path; the default (off) accepts everything.
        """
        with self.assertRaisesRegex(ValueError, "staged MXFP8 training"):
            _config(block_scaled=None)
        with self.assertRaisesRegex(ValueError, "staged MXFP8 training"):
            _config(block_scaled=dist_moe.BlockScaledConfig(pipeline="mega"))
        with self.assertRaisesRegex(TypeError, "bool"):
            _config(die_placement=1)
        self.assertFalse(_config(die_placement=False).die_placement)
        vmm = dist_moe.VmmConfig(total_scratch_capacity_factor=4.0)
        self.assertTrue(_config(vmm=vmm).die_placement)


class DieLayoutTest(unittest.TestCase):
    def _check_pair(self, pair: DiePair) -> None:
        self.assertEqual(pair.start % _GRANULE, 0)
        self.assertEqual(pair.boundary - pair.start, pair.end - pair.boundary)
        self.assertGreater(pair.end, pair.start)

    def test_layout_covers_the_buffer_with_aligned_pairs(self) -> None:
        """Sections tile the buffer exactly, and every pair is split at its middle.

        Exact equality: the section sizes sum to the allocation, each die pair
        gives both dies the same whole-granule share, and the total exceeds the
        ordinary buffer by at most three granules per pair (rounding), so the
        memory budget is unchanged in practice.
        """
        for layers in (1, 4):
            with self.subTest(layers_per_slot=layers):
                layout, ordinary = _layout(
                    _config(max_moe_layers_per_activation_slot=layers)
                )
                sections = layout.sections()
                self.assertEqual(sum(s for s, _ in sections), layout.total_bytes)
                for pair in (layout.h1, layout.grad_h2, layout.row_scale, layout.row):
                    self._check_pair(pair)
                self.assertEqual(layout.slot_pairs is None, layers != 1)
                for pair in layout.slot_pairs or ():
                    self._check_pair(pair)
                pairs = 4 + len(layout.slot_pairs or ())
                self.assertLessEqual(
                    layout.total_bytes, ordinary + 3 * pairs * _GRANULE + _GRANULE
                )
                self.assertEqual(
                    layout.scratch_general_end,
                    layout.h1.start,
                    "the h1 pair follows the ordinary scratch",
                )
                self.assertEqual(layout.row_scale.end, layout.row.start)

    def test_table_matches_layout(self) -> None:
        """The planner table lists each pair as (start, boundary, end) and each slot's end.

        It also carries the rows every pair holds and the buffer end, which
        the planner uses for a call that does not fit the pairs.
        """
        layout, _ = _layout(_config())
        table = layout.table()
        self.assertEqual(table[DIE_SCRATCH_BASE], layout.scratch_base)
        self.assertEqual(
            table[DIE_ROW_Q_PAIR : DIE_ROW_Q_PAIR + 3],
            [layout.row.start, layout.row.boundary, layout.row.end],
        )
        self.assertEqual(table[DIE_CAPACITY_ROWS], layout.capacity_rows)
        self.assertEqual(table[DIE_SCRATCH_TOP], layout.total_bytes)
        pair = layout.slot_pairs[0]
        self.assertEqual(
            table[DIE_SLOTS : DIE_SLOTS + 4],
            [layout.slot_general_ends[0], pair.start, pair.boundary, pair.end],
        )

    def test_host_section_sits_between_slots_and_scratch(self) -> None:
        """With host-backed scratch the host section follows the slots.

        Exact equality: the host section starts the scratch, is whole
        granules, and shifts every scratch piece up by exactly its size, so
        the device part and the pairs are the same as without it. The pairs
        hold the device capacity (``device_scratch_capacity_rows``); a call
        with more rows is planned through the whole scratch, host included.
        """
        # Device factor 1.0: at 2.0 this shape already reaches the receive
        # cap (T * EP * min(top_k, local experts) rows), leaving no host part.
        vmm = dist_moe.VmmConfig(total_scratch_capacity_factor=4.0)
        config = _config(vmm=vmm, device_scratch_capacity_factor=1.0)
        plan = api_impl.plan_memory(config, 4)
        self.assertLess(
            plan.device_scratch_capacity_rows, plan.total_scratch_capacity_rows
        )
        self.assertGreater(plan.host_scratch_bytes, 0)
        plain, _ = _layout(config)
        layout, _ = _layout(config, host_bytes=plan.host_scratch_bytes)
        host = layout.host_bytes
        self.assertEqual(host % _GRANULE, 0)
        self.assertGreaterEqual(host, plan.host_scratch_bytes)
        self.assertLess(host - plan.host_scratch_bytes, _GRANULE)
        self.assertEqual(layout.scratch_base, plain.scratch_base)
        self.assertEqual(layout.total_bytes, plain.total_bytes + host)
        self.assertEqual(layout.row.start, plain.row.start + host)
        self.assertEqual(layout.capacity_rows, plan.device_scratch_capacity_rows)
        kinds = [kind for _, kind in layout.sections()]
        self.assertEqual(kinds.count("host"), 1)
        host_index = kinds.index("host")
        # The slot's h1 pair ends below it; the ordinary scratch follows it.
        self.assertEqual(
            kinds[host_index - 1 : host_index + 2], ["die1", "host", "device"]
        )
        self.assertEqual(layout.die_bytes(), plain.die_bytes())


class MiddleSplitTest(unittest.TestCase):
    def test_picks_the_expert_boundary_nearest_the_middle_row(self) -> None:
        """The split is the expert boundary closest to half of the rows (ties: lower).

        The planner kernel and the staged kernels' schedulers implement the same
        rule; this host reference pins it on balanced, skewed and tied routing.
        """
        cases = {
            (128, 128, 128, 128): 2,
            (640, 128, 128, 128): 1,
            (128, 128, 128, 640): 3,
            (256, 0, 0, 256): 1,
            (128, 256): 1,
            (0, 0, 0, 0): 1,
        }
        for sizes, expected in cases.items():
            with self.subTest(sizes=sizes):
                self.assertEqual(middle_split_group(sizes), expected)


if __name__ == "__main__":
    unittest.main()


class DieSplitLayoutTest(unittest.TestCase):
    def test_each_tensor_meets_the_die_boundary_at_its_middle_group(self) -> None:
        """Each tensor's leading groups end exactly where its die-1 section begins.

        Exact equality on the section list: sections alternate die 0 / die 1,
        are whole granules, tile the allocation, and every tensor lies inside
        its own pair with groups ``[0, G // 2)`` below the boundary. Odd group
        counts put the smaller half on die 0.
        """
        for groups in (4, 5):
            sizes = [groups * 3 * _GRANULE, groups * 4096, groups * 512 * 1024]
            with self.subTest(groups=groups):
                sections, offsets, total = die_split_layout(sizes, groups, _GRANULE)
                self.assertEqual([kind for _, kind in sections], ["die0", "die1"] * 3)
                self.assertTrue(all(size % _GRANULE == 0 for size, _ in sections))
                self.assertEqual(sum(size for size, _ in sections), total)
                start = 0
                for i, nbytes in enumerate(sizes):
                    die0, die1 = sections[2 * i][0], sections[2 * i + 1][0]
                    boundary = start + die0
                    first = (groups // 2) * (nbytes // groups)
                    self.assertEqual(offsets[i] + first, boundary)
                    self.assertGreaterEqual(offsets[i], start)
                    self.assertLessEqual(offsets[i] + nbytes, boundary + die1)
                    start = boundary + die1

    def test_rejects_unsplittable_tensors(self) -> None:
        """One group, or a size that is not whole groups, cannot be split."""
        with self.assertRaisesRegex(ValueError, "two groups"):
            die_split_layout([4096], 1, _GRANULE)
        with self.assertRaisesRegex(ValueError, "do not split"):
            die_split_layout([4097], 4, _GRANULE)

    def test_small_or_single_group_weights_stay_in_ordinary_memory(self) -> None:
        """Too little data, or one expert, returns None before touching the GPU."""
        device = torch.device("cuda", 0)
        small = [((4, 1024, 1024), torch.float8_e4m3fn)]
        self.assertLess(4 << 20, MIN_DIE_SPLIT_BYTES)
        self.assertIsNone(empty_die_split(small, 4, device))
        self.assertIsNone(empty_die_split(small, 1, device))


class DieSplitArgumentTest(unittest.TestCase):
    def test_rejects_modes_other_than_mxfp8_training(self) -> None:
        """die_split is MXFP8 training only; other modes raise before any work.

        The check precedes device validation, so CPU tensors exercise it.
        """
        weight = torch.zeros(4, 256, 256, dtype=torch.bfloat16)
        mxfp8 = dist_moe.BlockScaledConfig()
        nvfp4 = dist_moe.BlockScaledConfig(format=dist_moe.BlockScaledFormat.NVFP4)
        with self.assertRaisesRegex(ValueError, "die_split supports"):
            dist_moe.prepare_block_scaled_weight(
                weight, mxfp8, inference=True, die_split=True
            )
        with self.assertRaisesRegex(ValueError, "die_split supports"):
            dist_moe.prepare_block_scaled_weight(
                weight, nvfp4, inference=True, die_split=True
            )


def _two_dies() -> bool:
    return torch.cuda.is_available() and locality_domain_count(0) == 2


def _location(address: int) -> Location:
    """Physical location of the VMM section holding ``address`` on GPU 0."""
    for region in get_active_regions(0).values():
        offset = address - region.va_base
        if 0 <= offset < region.total_size:
            for start, size, location in zip(
                region.section_offsets,
                region.section_sizes,
                region.section_locations,
            ):
                if start <= offset < start + size:
                    return location
    raise AssertionError(f"address {address:#x} is not in a VMM region")


@unittest.skipUnless(_two_dies(), "GPU with two dies required")
class DieSplitWeightGpuTest(unittest.TestCase):
    """``prepare_block_scaled_weight(..., die_split=True)`` on GPU 0."""

    def setUp(self) -> None:
        torch.cuda.set_device(0)
        generator = torch.Generator(device="cuda").manual_seed(0)
        # 4 experts x 2048 x 2048: 16 MiB of qdata, enough to be split.
        self.weight = torch.randn(
            4, 2048, 2048, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        self.config = dist_moe.BlockScaledConfig()

    def _operands(self, prepared) -> tuple[torch.Tensor, ...]:
        return prepared.fprop_data, prepared.fprop_scale, prepared.dgrad_scale

    def test_matches_ordinary_preparation_bit_for_bit(self) -> None:
        """Direct writes into die-split memory give the same operands.

        Exact equality of the raw bytes of qdata and both scale layouts
        against ordinary preparation, and qdata stays shared by FPROP and
        DGRAD.
        """
        plain = dist_moe.prepare_block_scaled_weight(self.weight, self.config)
        split = dist_moe.prepare_block_scaled_weight(
            self.weight, self.config, die_split=True
        )
        self.assertIsNotNone(split._die_pool)
        self.assertIs(split.fprop_data, split.dgrad_data)
        for a, b in zip(self._operands(plain), self._operands(split)):
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_leading_experts_sit_on_die_0(self) -> None:
        """Each operand's experts [0, E/2) are die-0 pages and the rest die-1.

        Checks the first and last byte of each half against the sections the
        VMM allocator mapped.
        """
        split = dist_moe.prepare_block_scaled_weight(
            self.weight, self.config, die_split=True
        )
        groups = self.weight.shape[0]
        for tensor in self._operands(split):
            nbytes = tensor.numel() * tensor.element_size()
            start = tensor.data_ptr()
            boundary = start + (groups // 2) * (nbytes // groups)
            self.assertEqual(_location(start), Location.DIE0)
            self.assertEqual(_location(boundary - 1), Location.DIE0)
            self.assertEqual(_location(boundary), Location.DIE1)
            self.assertEqual(_location(start + nbytes - 1), Location.DIE1)

    def test_refill_keeps_die_split_storage(self) -> None:
        """Refill with ``out`` reuses the die-split tensors and their pool.

        Exact equality of the refilled bytes against ordinary preparation of
        the new values; ``die_split`` is ignored when ``out`` is given.
        """
        split = dist_moe.prepare_block_scaled_weight(
            self.weight, self.config, die_split=True
        )
        updated = self.weight * 2
        refilled = dist_moe.prepare_block_scaled_weight(
            updated, self.config, out=split, die_split=True
        )
        expected = dist_moe.prepare_block_scaled_weight(updated, self.config)
        for a, b in zip(self._operands(split), self._operands(refilled)):
            self.assertIs(a, b)
        self.assertIs(refilled._die_pool, split._die_pool)
        for a, b in zip(self._operands(expected), self._operands(refilled)):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_memory_returns_when_the_prepared_weight_is_dropped(self) -> None:
        """Dropping the prepared weight unmaps its die-split region.

        After the last reference goes and the cache is emptied, the region
        that held the operands is no longer mapped.
        """
        split = dist_moe.prepare_block_scaled_weight(
            self.weight, self.config, die_split=True
        )
        address = split.fprop_data.data_ptr()
        self.assertEqual(_location(address), Location.DIE0)
        del split
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with self.assertRaisesRegex(AssertionError, "not in a VMM region"):
            _location(address)
