# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import torch
import torch.nn.functional as F

try:
    from flash_attn_interface import flash_attn_func as _flash_attn_func_impl
except ModuleNotFoundError:
    _flash_attn_func_impl = None


def flash_attn_func(q, k, v):
    if _flash_attn_func_impl is not None:
        dtype = torch.float8_e4m3fn
        return _flash_attn_func_impl(q.to(dtype), k.to(dtype), v.to(dtype)).to(q.dtype)

    # Fallback path when flash-attn-3 is not installed.
    # Inputs are expected in shape: (batch, seq_len, num_heads, head_dim).
    attn_output = F.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3).contiguous(),
        k.permute(0, 2, 1, 3).contiguous(),
        v.permute(0, 2, 1, 3).contiguous(),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
    )
    return attn_output.permute(0, 2, 1, 3).contiguous()
