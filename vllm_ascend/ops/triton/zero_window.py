# SPDX-License-Identifier: Apache-2.0
"""Overlap DSpark next-page clearing with GLM5.3 target projections."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

from .zero_window_layout import page_tiles, zero_window_state

_ZERO_GRID = (16,)
_active_capture: ContextVar["ZeroWindowPlan | None"] = ContextVar("zero_window_capture", default=None)


@triton.jit(do_not_specialize=["window"])
def _zero_kv_window_kernel(
    addrs,
    strides,
    page_sizes,
    segments,
    offsets,
    block_state,
    window,
    INDEX_TYPE: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    TILE_WORDS: tl.constexpr,
):
    tiles = tl.load(block_state).to(INDEX_TYPE)
    remainder = tl.load(block_state + 1).to(INDEX_TYPE)
    length = tiles + (window < remainder).to(INDEX_TYPE)
    if length > 0:
        first = window * tiles + tl.minimum(window, remainder)
        columns = tl.arange(0, TILE_WORDS).to(tl.int64)
        zeros = tl.zeros((TILE_WORDS,), dtype=tl.int32)
        for index in range(first + tl.program_id(0), first + length, tl.num_programs(0)):
            block_id = tl.load(block_state + 2 + index // TILES_PER_PAGE)
            tile = index % TILES_PER_PAGE
            segment = tl.load(segments + tile)
            start = tl.load(offsets + tile)
            base = tl.cast(tl.load(addrs + segment), tl.pointer_type(tl.int32))
            stride = tl.load(strides + segment)
            page_size = tl.load(page_sizes + segment)
            words = start + columns
            tl.store(base + block_id * stride + words, zeros, mask=words < page_size)


class ZeroWindowLayout(NamedTuple):
    buffers: tuple[torch.Tensor, ...]
    tiles_per_page: int
    tile_words: int
    stream: torch.npu.Stream


def make_zero_layout(metas: list, device: torch.device) -> ZeroWindowLayout | None:
    """Share the target and draft KV segment layout across all captured graphs."""
    metas = [meta for meta in metas if meta is not None]
    if not metas:
        return None
    addrs, strides, sizes = ([v for meta in metas for v in meta[i].cpu().tolist()] for i in range(3))
    tile_words = min(meta[4] for meta in metas)
    tiles = page_tiles(sizes, tile_words)
    if not tiles:
        return None
    segments, offsets = zip(*tiles, strict=True)
    buffers = (
        torch.tensor(addrs, device=device, dtype=torch.uint64),
        torch.tensor(strides, device=device, dtype=torch.int64),
        torch.tensor(sizes, device=device, dtype=torch.int64),
        torch.tensor(segments, device=device, dtype=torch.int32),
        torch.tensor(offsets, device=device, dtype=torch.int32),
    )
    return ZeroWindowLayout(buffers, len(tiles), tile_words, torch.npu.Stream(device=device))


class ZeroWindowPlan:
    def __init__(self, layout: ZeroWindowLayout, device: torch.device, max_ids: int) -> None:
        self.layout = layout
        self.max_ids = max_ids
        self.index_type = tl.int32 if max_ids * layout.tiles_per_page + _ZERO_GRID[0] < 2**31 else tl.int64
        self.events: list[torch.npu.Event] = []
        self.stream = layout.stream
        self.drain = torch.npu.Event()
        self.block_state = torch.zeros(max_ids + 2, device=device, dtype=torch.int64)
        # Compile with zero work before entering capture.
        self._launch(0)

    @property
    def num_windows(self) -> int:
        return len(self.events)

    def _launch(self, window: int) -> None:
        _zero_kv_window_kernel[_ZERO_GRID](
            *self.layout.buffers,
            self.block_state,
            window,
            INDEX_TYPE=self.index_type,
            TILES_PER_PAGE=self.layout.tiles_per_page,
            TILE_WORDS=self.layout.tile_words,
        )

    def set_block_ids(self, ids: list[int]) -> None:
        if len(ids) > self.max_ids or not self.num_windows:
            raise ValueError("Invalid block count or missing captured zero windows")
        state = zero_window_state(ids, self.layout.tiles_per_page, self.num_windows)
        async_tensor_h2d(state, out=self.block_state[: len(state)])

    def clear_block_ids(self) -> None:
        self.block_state[:2].zero_()

    @contextmanager
    def capture(self) -> Iterator[None]:
        token = _active_capture.set(self)
        try:
            yield
        finally:
            _active_capture.reset(token)
            if self.events:
                self.drain.record(self.stream)
                torch.npu.current_stream().wait_event(self.drain)

    def before_projection(self) -> None:
        window = self.num_windows
        event = torch.npu.current_stream().record_event()
        self.events.append(event)
        self.stream.wait_event(event)
        with torch.npu.stream(self.stream):
            self._launch(window)


def before_dspark_projection() -> None:
    # The marked projection runs inside the GLM KDA custom op during real capture.
    plan = _active_capture.get()
    if plan is not None:
        plan.before_projection()
