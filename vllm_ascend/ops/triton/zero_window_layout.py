# SPDX-License-Identifier: Apache-2.0
from collections.abc import Sequence


def page_tiles(page_sizes: Sequence[int], tile_words: int) -> list[tuple[int, int]]:
    """Map each tile in one physical page to a KV segment and word offset."""
    return [(segment, offset) for segment, size in enumerate(page_sizes) for offset in range(0, size, tile_words)]


def zero_window_state(ids: Sequence[int], tiles_per_page: int, num_windows: int) -> list[int]:
    """The first remainder windows get one extra tile. Both counts are zero for an idle replay."""
    tiles, remainder = divmod(len(ids) * tiles_per_page, num_windows)
    return [tiles, remainder, *ids]
