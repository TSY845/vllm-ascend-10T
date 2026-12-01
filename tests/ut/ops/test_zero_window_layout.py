# SPDX-License-Identifier: Apache-2.0
import unittest

from vllm_ascend.ops.triton.zero_window_layout import partition_zero_tiles


class WindowLayoutTest(unittest.TestCase):
    def test_partitions_all_work_for_one_to_four_ids(self):
        page_sizes = [1, 17, 128, 0, 29, 81, 7, 48, 2048]
        tile_words = 16
        num_windows = 59
        segments, offsets, boundaries = partition_zero_tiles(page_sizes, tile_words, 4, num_windows)
        tiles = list(zip(segments, offsets, strict=True))

        self.assertEqual(boundaries[0], [0] * (num_windows + 1))
        for num_ids in range(1, 5):
            bounds = boundaries[num_ids]
            self.assertEqual(len(bounds), num_windows + 1)
            self.assertEqual(bounds[0], 0)
            self.assertEqual(bounds[-1], num_ids * len(tiles))
            covered = [[[] for _ in page_sizes] for _ in range(num_ids)]
            budget = sum(page_sizes) * num_ids / num_windows
            for first, end in zip(bounds[:-1], bounds[1:], strict=True):
                self.assertLess(first, end)
                batch_words = 0
                for index in range(first, end):
                    page, tile = divmod(index, len(tiles))
                    segment, offset = tiles[tile]
                    span = range(offset, min(offset + tile_words, page_sizes[segment]))
                    covered[page][segment].extend(span)
                    batch_words += len(span)
                self.assertLessEqual(abs(batch_words - budget), tile_words)
            self.assertEqual(covered, [[list(range(size)) for size in page_sizes]] * num_ids)

    def test_layout_can_have_empty_windows(self):
        segments, offsets, boundaries = partition_zero_tiles([0, 3, 0], 4, 1, 59)
        self.assertEqual(segments, [1])
        self.assertEqual(offsets, [0])
        self.assertEqual(boundaries[1][0], 0)
        self.assertEqual(boundaries[1][-1], 1)
        lengths = [end - first for first, end in zip(boundaries[1][:-1], boundaries[1][1:], strict=True)]
        self.assertEqual(sorted(lengths), [0] * 58 + [1])

    def test_empty_layout_has_no_work(self):
        self.assertEqual(partition_zero_tiles([], 4, 1, 3), ([], [], [[0] * 4, [0] * 4]))


if __name__ == "__main__":
    unittest.main()
