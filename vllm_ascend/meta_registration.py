import torch
from torch.library import Library

from vllm_ascend import envs
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# This file provides a template and registration utilities for writing "meta" implementations
# of custom operators in Python for the vllm_ascend project.
#
# We offer two ways to implement meta implementations for custom ops:
#   1. Python meta implementation (as shown in this file): Write a Python function that
#      takes the same arguments as your operator and returns empty tensors with the correct
#      shapes and dtypes. This is useful for rapid prototyping and for ops that are only
#      used in Python.
#   2. C++ meta implementation: You can also implement the meta function in C++ for better
#      performance or to match the C++ op logic more closely. See `torch_binding_meta.cpp`
#      for examples of C++ meta implementations and how to register them.
#
# Both approaches enable tracing, export, and shape inference in PyTorch and vLLM, which
# is essential for supporting `torch.compile` and aclgraph.

# How to add a new meta implementation in Python:
# -------------------------------------
# 1. Write a Python function that takes the same arguments as your operator, and returns
#    empty tensors (using torch.empty_like, torch.empty, etc.) with the correct shapes and dtypes.
#    Do NOT perform any real computation or allocate device memory.
#
# 2. Register your meta function using `register_meta_if_necessary`, providing:
#    - The namespace (usually "_C_ascend" for custom ops)
#    - The operator name (as registered in C++)
#    - The Python meta function
#    - (Optional) The overload name, if your op has overloads
#
# 3. The registration utility will check if a meta implementation already exists for your op,
#    and only register if necessary. This avoids duplicate registrations.
#
# 4. When developing new custom ops, always provide a meta implementation to enable tracing,
#    export, and shape inference in PyTorch and vLLM to enable the capture of `torch.compile`
#    and aclgraph.
#
# For more details, see: https://pytorch.org/docs/stable/notes/extending.html#meta-tensors

lib = Library("_C_ascend", "IMPL")


def register_meta_if_necessary(ns: str, op_name: str, fn, overload: str = ""):
    if overload != "":
        op_name = op_name + "." + overload
    schema_to_find = ns + "::" + op_name
    meta_impl_list = torch._C._dispatch_get_registrations_for_dispatch_key("Meta")
    if schema_to_find in meta_impl_list:
        return
    # The op may not be compiled into the extension for the current SoC
    # (e.g. direct kernels are excluded on ascend950); skip in that case.
    if not hasattr(getattr(torch.ops, ns), op_name.split(".")[0]):
        return
    lib.impl(op_name, fn, "Meta")


def bgmv_expand_meta(
    x: torch.Tensor, weight: torch.Tensor, indices: torch.Tensor, y: torch.Tensor, slice_offset: int, slice_size: int
):
    y_out = torch.empty_like(y)
    return y_out


def sgmv_expand_meta(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
    y: torch.Tensor,
    slice_offset: int,
    slice_size: int,
):
    y_out = torch.empty_like(y)
    return y_out


if get_current_hardware_profile().supports(HardwareCapability.BGMV_SGMV_META_REGISTRATION):
    register_meta_if_necessary("_C_ascend", "bgmv_expand", bgmv_expand_meta)
    register_meta_if_necessary("_C_ascend", "sgmv_expand", sgmv_expand_meta)

_ep8_qsfa_library = envs.VLLM_ASCEND_GLM53_QSFA_LIBRARY
if _ep8_qsfa_library:
    torch.ops.load_library(_ep8_qsfa_library)

    @torch.library.register_fake("x50063558_qsfa::queued")
    def _ep8_qsfa_fake(query, kv, indices, block_table, query_lengths, kv_lengths, scale, kpool=1):
        return torch.empty_like(query, memory_format=torch.contiguous_format)

    if hasattr(torch.ops.x50063558_qsfa, "pool_key_indexer"):

        @torch.library.register_fake("x50063558_qsfa::pool_key_indexer")
        def _ep8_pool_key_indexer_fake(
            query,
            key,
            weights,
            pool_tail,
            query_lengths,
            key_lengths,
            block_table,
            query_scale,
            key_scale,
            topk,
            output_mode=2,
        ):
            # Match the compact and expanded four-key pool ABI.
            pool_size = 4
            width = topk // pool_size if output_mode == 2 else topk + pool_size - 1
            indices = torch.empty((query.shape[0], width), device=query.device, dtype=torch.int32)
            values = torch.empty((0,), device=query.device, dtype=torch.float32)
            return indices, values
