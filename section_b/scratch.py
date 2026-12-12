"""Masked scaled dot-product attention in plain PyTorch."""

import math

import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """Attend over keys. True in key_padding_mask means ignore that key."""
    # Compute scores in float32 for half-precision inputs to avoid overflow.
    dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    scores = q.to(dtype) @ k.to(dtype).transpose(-2, -1)
    scores = scores / math.sqrt(q.size(-1))

    if causal:
        future = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, -torch.inf)
    if key_padding_mask is not None:
        padding = key_padding_mask.to(device=q.device)[:, None, None, :]
        scores = scores.masked_fill(padding, -torch.inf)

    # A query with no visible keys gets a zero output and finite gradients.
    empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
    weights = scores.masked_fill(empty, 0).softmax(dim=-1)
    weights = weights.masked_fill(empty, 0)
    return (weights @ v.to(dtype)).to(v.dtype)
