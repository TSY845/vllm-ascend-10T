# SPDX-License-Identifier: Apache-2.0
"""Keep SWA replay retention aligned with GLM's whole-page KDA checkpoints."""
import pytest
import torch

from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager, register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec, SlidingWindowSpec

from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, register_ascend_kv_cache_specs
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator

pytestmark = pytest.mark.cpu_test


def test_glm_kpool_retains_swa_window_at_materialized_kda_checkpoint():
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    swa = SlidingWindowSpec(block_size=128, num_kv_heads=1, head_size=8,
                            dtype=torch.bfloat16, sliding_window=2048, is_draft=True)
    specs = [
        FullAttentionSpec(block_size=8960, num_kv_heads=1, head_size=8, dtype=torch.float32),
        AscendIndexerKPoolTailSpec(block_size=4, ring_capacity=11, sliding_window=4,
                                  compress_ratio=4, num_kv_heads=1, head_size=128, dtype=torch.float32),
        MambaSpec(block_size=8960, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align"),
        swa,
    ]
    config = KVCacheConfig(num_blocks=512, kv_cache_tensors=[],
                          kv_cache_groups=[KVCacheGroupSpec([f"layer{i}"], s) for i, s in enumerate(specs)],
                          prefix_cache_retention_interval=0)
    coordinator = AscendHybridKVCacheCoordinator(
        config, max_model_len=268288, use_eagle=False, enable_caching=True,
        enable_kv_cache_events=False, dcp_world_size=1, pcp_world_size=1,
        hash_block_size=128, scheduler_block_size=8960)
    alignment = coordinator._cache_hit_alignment_tokens
    mask = SlidingWindowManager.reachable_block_mask(
        0, 262144 // 128, alignment, swa, False, retention_interval=0,
        reachable_boundaries=replay_boundaries(262144, 8960, False, 0))
    # The sparse-index scheduler saves KDA at 259840, not at 262016.
    # A hybrid prefix hit needs the complete SWA window at the former.
    checkpoint = 259840 // 128
    need = (2048 - 1 + 127) // 128
    assert all(mask[checkpoint - need:checkpoint]), (alignment, sum(mask))
    assert alignment == 8960
