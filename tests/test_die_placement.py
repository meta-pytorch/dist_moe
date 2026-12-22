# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Die placement (``Config.die_placement``): configuration, layout and split rule.

These are CPU tests. Execution on a GPU with two dies is covered by the
isolated benchmark's ``locality="all"`` cases, whose numerics are checked
against the dense reference like every other case, and, with host-backed
scratch, by ``test_dist_moe_vmm.DiePlacementHostScratchTest``.
"""

import unittest

import dist_moe
import dist_moe.api as api_impl
from dist_moe._activation_buffer_planner_kernel import (
    DIE_CAPACITY_ROWS,
    DIE_ROW_Q_PAIR,
    DIE_SCRATCH_BASE,
    DIE_SCRATCH_TOP,
    DIE_SLOTS,
)
from dist_moe._die_placement import DiePair, plan_die_layout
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
