# SPDX-License-Identifier: Apache-2.0
from bisect import bisect_left
from collections.abc import Sequence


def partition_zero_tiles(
    page_sizes: Sequence[int], tile_words: int, max_ids: int, num_windows: int
) -> tuple[list[int], list[int], list[list[int]]]:
    """Split all pages for each possible ID count into equal-word windows."""
    segments: list[int] = []
    offsets: list[int] = []
    prefix_words = [0]
    for segment, size in enumerate(page_sizes):
        for offset in range(0, size, tile_words):
            segments.append(segment)
            offsets.append(offset)
            prefix_words.append(prefix_words[-1] + min(tile_words, size - offset))

    page_words = prefix_words[-1]
    if not page_words:
        return segments, offsets, [[0] * (num_windows + 1) for _ in range(max_ids + 1)]

    boundaries = []
    for num_ids in range(max_ids + 1):
        row = []
        for window in range(num_windows + 1):
            page, words = divmod(window * num_ids * page_words // num_windows, page_words)
            row.append(page * len(segments) + bisect_left(prefix_words, words))
        boundaries.append(row)
    return segments, offsets, boundaries
