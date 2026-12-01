# SPDX-License-Identifier: Apache-2.0
"""Overlap DSpark next-page clearing with GLM5.3 target projections."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch_npu
from vllm.logger import logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d, direct_register_custom_op

from .zero_window_layout import partition_zero_tiles

# Measured on A5 EP16, 32 verification tokens, SWA scheduler block size 128.
NUM_REQUESTS = 4
TOKENS_PER_REQUEST = 8
TOKENS = NUM_REQUESTS * TOKENS_PER_REQUEST
_ZERO_GRID = (16,)
_PROJECTIONS = 59
_active_capture: ContextVar["ZeroWindowPlan | None"] = ContextVar("zero_window_capture", default=None)


@triton.jit(do_not_specialize=["window"])
def _zero_kv_window_kernel(
    addrs,
    strides,
    page_sizes,
    segments,
    offsets,
    block_state,
    boundaries,
    window,
    NUM_BOUNDARIES: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    TILE_WORDS: tl.constexpr,
):
    num_ids = tl.load(block_state)
    if num_ids > 0:
        boundary = boundaries + num_ids * NUM_BOUNDARIES + window
        first = tl.load(boundary)
        end = tl.load(boundary + 1)
        columns = tl.arange(0, TILE_WORDS).to(tl.int64)
        zeros = tl.zeros((TILE_WORDS,), dtype=tl.int32)
        for index in range(first + tl.program_id(0), end, tl.num_programs(0)):
            block_id = tl.load(block_state + 1 + index // TILES_PER_PAGE)
            tile = index % TILES_PER_PAGE
            segment = tl.load(segments + tile)
            start = tl.load(offsets + tile)
            base = tl.cast(tl.load(addrs + segment), tl.pointer_type(tl.int32))
            stride = tl.load(strides + segment)
            page_size = tl.load(page_sizes + segment)
            words = start + columns
            tl.store(base + block_id * stride + words, zeros, mask=words < page_size)


class ZeroWindowPlan:
    def __init__(self, metas: list, device: torch.device) -> None:
        self.events: list[torch.npu.Event] = []
        self.seen = 0
        self.recorded = 0
        metas = [meta for meta in metas if meta is not None]
        if not metas:
            return

        # Flatten both KV components through the same layout for every ID count.
        addrs, strides, sizes = ([value for meta in metas for value in meta[i].cpu().tolist()] for i in range(3))
        self.tile_words = min(meta[4] for meta in metas)
        segments, offsets, boundaries = partition_zero_tiles(sizes, self.tile_words, NUM_REQUESTS, _PROJECTIONS)
        if not segments:
            return

        self.tiles_per_page = len(segments)
        self.stream = torch.npu.Stream(device=device)
        self.drain = torch.npu.Event()
        self.events = [torch.npu.Event() for _ in range(_PROJECTIONS)]
        # Entry zero is the valid ID count. Only the following valid IDs are loaded.
        self.block_state = torch.zeros(NUM_REQUESTS + 1, device=device, dtype=torch.int64)
        self.args = (
            torch.tensor(addrs, device=device, dtype=torch.uint64),
            torch.tensor(strides, device=device, dtype=torch.int64),
            torch.tensor(sizes, device=device, dtype=torch.int64),
            torch.tensor(segments, device=device, dtype=torch.int32),
            torch.tensor(offsets, device=device, dtype=torch.int32),
            self.block_state,
            torch.tensor(boundaries, device=device, dtype=torch.int32),
        )
        # Warm up with no active IDs before capture.
        self._launch(0)
        logger.info("DSpark zero windows planned: %d projections, up to %d block IDs", _PROJECTIONS, NUM_REQUESTS)

    def _launch(self, window: int) -> None:
        _zero_kv_window_kernel[_ZERO_GRID](
            *self.args,
            window,
            NUM_BOUNDARIES=_PROJECTIONS + 1,
            TILES_PER_PAGE=self.tiles_per_page,
            TILE_WORDS=self.tile_words,
        )

    def set_block_ids(self, ids: list[int]) -> int:
        count = min(len(ids), NUM_REQUESTS)
        async_tensor_h2d([count, *ids[:count]], out=self.block_state[: count + 1])
        return count

    def clear_block_ids(self) -> None:
        self.block_state[:1].zero_()

    @contextmanager
    def capture(self) -> Iterator[None]:
        self.seen = self.recorded = 0
        token = _active_capture.set(self)
        try:
            yield
        finally:
            _active_capture.reset(token)
            if self.recorded:
                self.drain.record(self.stream)
                torch.npu.current_stream().wait_event(self.drain)

    def before_projection(self) -> None:
        window = self.seen
        self.seen += 1
        if window >= len(self.events):
            return
        event = self.events[window]
        event.record()
        self.stream.wait_event(event)
        with torch.npu.stream(self.stream):
            self._launch(window)
        self.recorded += 1

    def is_complete(self) -> bool:
        return self.seen == self.recorded == _PROJECTIONS


def is_window_projection(weight_scale: torch.Tensor) -> bool:
    return weight_scale.shape == (96, 24896, 2)


def _window_quant_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    pertoken_scale: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
    group_size: int,
) -> torch.Tensor:
    # The Python capture state is consulted at runtime, outside Dynamo tracing.
    plan = _active_capture.get()
    if plan is not None and x.shape == (TOKENS, 6144):
        plan.before_projection()
    return torch_npu.npu_quant_matmul(
        x,
        weight,
        weight_scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=pertoken_scale,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=bias,
        output_dtype=output_dtype,
        group_sizes=[1, 1, group_size],
    )


def _window_quant_matmul_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    pertoken_scale: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
    group_size: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight_scale.shape[1]), dtype=output_dtype)


direct_register_custom_op(
    op_name="dspark_window_quant_matmul",
    op_func=_window_quant_matmul,
    fake_impl=_window_quant_matmul_fake,
    dispatch_key="PrivateUse1",
)
