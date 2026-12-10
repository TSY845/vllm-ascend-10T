/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <torch_npu/csrc/aten/common/from_blob.h>

namespace vllm_ascend {

// DeepGEMM returns row-major views of borrowed HCCL storage. Give ACLNN an
// NPUStorageImpl descriptor without copying data or changing its layout.
inline at::Tensor deepgemm_borrow_npu_view(const at::Tensor& view, const at::Tensor& owner)
{
    TORCH_CHECK(view.is_contiguous() && owner.is_contiguous() &&
                view.device() == owner.device() && owner.scalar_type() == at::kChar,
                "Expected a contiguous view and its symmetric NPU buffer");
    const auto address = reinterpret_cast<uintptr_t>(view.data_ptr());
    const auto base = reinterpret_cast<uintptr_t>(owner.data_ptr());
    TORCH_CHECK(address >= base && address - base <= owner.nbytes() &&
                view.nbytes() <= owner.nbytes() - (address - base),
                "DeepGEMM view must stay within the symmetric buffer");
    return at_npu::native::from_blob(view.data_ptr(), view.sizes(),
                                     [owner](void*) {}, view.options());
}

// ACLNN compares yOut's view shape with x's, so an FP4 output must carry the
// logical [rows, hidden] shape even though the caller-owned storage is packed
// [rows, hidden / 2] bytes. Build that descriptor over the packed buffer; the
// outcome is destroyed by ReleaseConvertTypes inside EXEC_NPU_CMD.
inline aclTensor* make_fp4_output_tensor(const at::Tensor& x, const at::Tensor& out)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is unavailable");
    // The packed output is always contiguous, independently of x's layout.
    std::vector<int64_t> strides(static_cast<size_t>(x.dim()));
    int64_t stride = 1;
    for (int64_t dim = x.dim() - 1; dim >= 0; --dim) {
        strides[static_cast<size_t>(dim)] = stride;
        stride *= x.size(dim);
    }
    // FP4 elements are four bits: x.numel() elements occupy out.nbytes() bytes.
    const int64_t storage_dims[] = {x.numel()};
    return aclCreateTensor(x.sizes().data(), x.dim(), ACL_FLOAT4_E2M1,
                           strides.data(), 0, ACL_FORMAT_ND,
                           storage_dims, 1, out.data_ptr());
}

// MXFP8 E4M3 or MXFP4 E2M1, per-32 RINT quantization into caller-owned
// communication storage. Keep raw scale bytes at the graph boundary: Inductor
// cannot decompose auto_functionalized_v2 nodes with E8M0 inputs. Reinterpret
// them only for ACLNN. `dst_type` is an ACL data type (36 = FP8 E4M3, 40 = FP4
// E2M1); the FP4 output is a packed [rows, hidden / 2] byte view.
inline void dynamic_mx_quant_out(const at::Tensor& x, at::Tensor out, at::Tensor scale,
                                 int64_t dst_type)
{
    if (x.numel() == 0) {
        return;
    }
    constexpr int64_t axis = -1;
    constexpr int64_t block_size = 32;
    constexpr int64_t scale_algorithm = 0;
    char round_mode[] = "rint";
    char* mode = round_mode;
    auto mx_scale = scale.view(at::kFloat8_e8m0fnu);
    if (dst_type == ACL_FLOAT4_E2M1) {
        TORCH_CHECK(out.nbytes() * 4 == x.nbytes(),
                    "FP4 output must be the packed [rows, hidden / 2] byte view");
        auto out_fp4 = make_fp4_output_tensor(x, out);
        EXEC_NPU_CMD(aclnnDynamicMxQuant, x, axis, mode, dst_type,
                     block_size, scale_algorithm, out_fp4, mx_scale);
    } else {
        EXEC_NPU_CMD(aclnnDynamicMxQuant, x, axis, mode, dst_type,
                     block_size, scale_algorithm, out, mx_scale);
    }
}

} // namespace vllm_ascend
