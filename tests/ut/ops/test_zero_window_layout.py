# SPDX-License-Identifier: Apache-2.0
import unittest

from vllm_ascend.ops.triton.zero_window_layout import page_tiles, zero_window_state


class WindowLayoutTest(unittest.TestCase):
    def test_tiles_cover_partial_and_empty_segments(self):
        self.assertEqual(page_tiles([0, 1, 0, 19, 16], 16), [(1, 0), (3, 0), (3, 16), (4, 0)])
        self.assertEqual(page_tiles([], 16), [])

    def test_work_state_preserves_all_ids_and_balances_nondivisible_counts(self):
        ids = [81, 2, 43, 17, 103, 29, 6]
        for num_windows in (1, 3, 59, 81):
            with self.subTest(num_windows=num_windows):
                tiles, remainder, *state_ids = zero_window_state(ids, tiles_per_page=9, num_windows=num_windows)
                self.assertEqual(state_ids, ids)
                self.assertEqual(tiles * num_windows + remainder, len(ids) * 9)
                self.assertLess(remainder, num_windows)

    def test_empty_replay_does_no_work(self):
        self.assertEqual(zero_window_state([], tiles_per_page=100, num_windows=17), [0, 0])


if __name__ == "__main__":
    unittest.main()
