// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <limits>
#include <torch/library.h>

#include "queued_op_api_common.h"

namespace {
at::Tensor queued_qsfa(const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
                       const at::Tensor& block_table, const at::Tensor& query_lengths, const at::Tensor& kv_lengths,
                       double scale, int64_t kpool) {
  TORCH_CHECK(query.dim() == 3 && query.size(-1) == 512 && query.is_contiguous(),
              "expected a contiguous TND query with 512 features");
  TORCH_CHECK(kv.dim() == 4 && kv.size(-1) == 528 && kv.size(1) == 128, "expected 528-byte paged KV");
  const c10::optional<at::Tensor> absent;
  constexpr auto unlimited = std::numeric_limits<int64_t>::max();
  static char tnd[] = "TND";
  static char pa_bsnd[] = "PA_BSND";
  char* query_layout = tnd;
  char* kv_layout = pa_bsnd;
  const int64_t quant_mode = 2;
  TORCH_CHECK(kpool == 1 || kpool == 4, "kpool must be 1 or 4");
  const int64_t sparse_mode = 3;
  const int64_t attention_mode = 2;
  const int64_t scale_mode = 1;
  // The E4M3FN cache carries one FP32 scale per 128 KV channels.
  const int64_t quant_group_size = 128;
  const int64_t rope_dims = 0;
  const bool return_lse = false;
  auto output = at::empty(query.sizes(), query.options());
  auto softmax_max = at::empty({0}, query.options().dtype(at::kFloat));
  auto softmax_sum = at::empty({0}, query.options().dtype(at::kFloat));

  EXEC_NPU_CMD(aclnnKvQuantSparseFlashAttentionV2, query, kv, kv, indices, absent, absent, block_table, query_lengths,
               kv_lengths, absent, scale, quant_mode, quant_mode, kpool, query_layout, kv_layout, sparse_mode,
               unlimited, unlimited, attention_mode, scale_mode, quant_group_size, rope_dims, return_lse, output,
               softmax_max, softmax_sum);
  return output;
}
std::tuple<at::Tensor, at::Tensor> pool_key_indexer(const at::Tensor& query, const at::Tensor& key,
                                                    const at::Tensor& weights, const at::Tensor& pool_tail,
                                                    const at::Tensor& query_lengths, const at::Tensor& key_lengths,
                                                    const at::Tensor& block_table, const at::Tensor& query_scale,
                                                    const at::Tensor& key_scale, int64_t topk, int64_t output_mode) {
  // The compact QSFA ABI consumes logical IDs for four-key pools.
  constexpr int64_t pool_size = 4;
  constexpr int64_t mask_mode = 3;
  constexpr int64_t quant_mode = 0;
  constexpr bool return_values = false;
  TORCH_CHECK(topk > 0 && topk % pool_size == 0, "topk must be a positive multiple of four");
  // PoolKeyIndexer V2 output modes 0 and 2 return expanded IDs and pool IDs.
  constexpr int64_t expanded_indices = 0;
  constexpr int64_t pool_indices = 2;
  TORCH_CHECK(output_mode == expanded_indices || output_mode == pool_indices, "invalid index output mode");
  static char tnd[] = "TND";
  static char pa_bbnd[] = "PA_BBND";
  char* query_layout = tnd;
  char* kv_layout = pa_bbnd;
  const int64_t width = output_mode == pool_indices ? topk / pool_size : topk + pool_size - 1;
  auto indices = at::empty({query.size(0), width}, query.options().dtype(at::kInt));
  auto values = at::empty({0}, query.options().dtype(at::kFloat));
  const int64_t key_stride = key.stride(0);
  const int64_t scale_stride = key_scale.stride(0);
  EXEC_NPU_CMD_WITH_WORKSPACE("aclnnPoolKeyIndexerV2TensorGetWorkspaceSize", aclnnPoolKeyIndexerV2, query, key, weights,
                              pool_tail, query_lengths, key_lengths, block_table, query_scale, key_scale, topk,
                              pool_size, query_layout, kv_layout, mask_mode, quant_mode, return_values, key_stride,
                              scale_stride, output_mode, indices, values);
  return {indices, values};
}
}  // namespace

TORCH_LIBRARY(x50063558_qsfa, m) {
  m.def(
      "queued(Tensor query, Tensor kv, Tensor indices, Tensor block_table, "
      "Tensor query_lengths, Tensor kv_lengths, float scale, int kpool=1) -> Tensor");
  m.def(
      "pool_key_indexer(Tensor query, Tensor key, Tensor weights, Tensor pool_tail, "
      "Tensor query_lengths, Tensor key_lengths, Tensor block_table, Tensor query_scale, "
      "Tensor key_scale, int topk, int output_mode=2) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(x50063558_qsfa, PrivateUse1, m) {
  m.impl("queued", queued_qsfa);
  m.impl("pool_key_indexer", pool_key_indexer);
}
