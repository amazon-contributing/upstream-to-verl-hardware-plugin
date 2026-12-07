# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""SDK 2.34 dense Qwen3 actor policy for BF16 sequence-sharded attention."""

from functools import partial
from types import MethodType
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .kernel import load_ring_kernel

# SDK 2.34 attention_cte switches to multiple K sections above 10K tokens for head_dim <= 128.
_MAX_SINGLE_SECTION_TOKENS = 10 * 1024


class _DenseRing(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mesh, scale):
        from torch_neuronx.distributed.tensor.cp_ring_handler import _broadcast_kv_for_gqa

        k, v = _broadcast_kv_for_gqa(key, value, query.shape[1])
        run = load_ring_kernel()
        args = dict(
            replica_groups=(tuple(dist.get_process_group_ranks(mesh.get_group())),),
            num_workers=mesh.size(),
            softmax_scale=scale,
            use_causal_mask=True,
            training=True,
            tp_q=True,
            tp_k=True,
        )
        # Each rank owns its query rows. Use the same softmax maximum for all of their KV blocks.
        neg_max = run(query, k, v, **args, return_negmax=True)
        out, lse = run(query, k, v, **args, fixed_negmax=neg_max)
        ctx.save_for_backward(query, key, value, out, lse.transpose(-2, -1).reshape(*query.shape[:3]))
        ctx.mesh, ctx.scale = mesh, scale
        return out

    @staticmethod
    def backward(ctx, dout):
        from torch_neuronx.distributed.tensor.cp_ring_handler import _scaled_dot_product_monolithic_ring_bwd

        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv, _ = _scaled_dot_product_monolithic_ring_bwd(ctx.mesh, dout, q, k, v, out, lse, True, ctx.scale)
        return dq, dk, dv, None, None


def _attend(fallback, mesh, q, k, v, *, attention_masks=None, scale=None, enable_gqa=False, is_causal=True, **kwargs):
    from torch.distributed.tensor import DTensor

    # TorchTitan calls this inside the TP local_map, with (B, sequence, heads, dim).
    # Preserve the SDK dispatcher for masks, other dtypes, and multi-section shards.
    if (
        is_causal
        and attention_masks is None
        and (scale is None or scale > 0)
        and not any(isinstance(x, DTensor) for x in (q, k, v))
        and q.size(1) <= _MAX_SINGLE_SECTION_TOKENS
        and (enable_gqa or q.size(2) == k.size(2))
    ):
        from torch_neuronx.distributed.tensor.cp_ring_handler import _use_ring_kernel

        query, key, value = (x.transpose(1, 2) for x in (q, k, v))
        if torch.is_autocast_enabled("neuron") and torch.get_autocast_dtype("neuron") == torch.bfloat16:
            query, key, value = (x.to(torch.bfloat16) if x.dtype == torch.float32 else x for x in (query, key, value))
        if all(x.dtype == torch.bfloat16 for x in (query, key, value)) and _use_ring_kernel(
            query, key, value, None, 0.0, True, mesh.size(), scale
        ):
            return _DenseRing.apply(query, key, value, mesh, q.size(-1) ** -0.5 if scale is None else scale).transpose(
                1, 2
            )
    return fallback(
        q, k, v, attention_masks=attention_masks, scale=scale, enable_gqa=enable_gqa, is_causal=is_causal, **kwargs
    )


def _apply_cp(modules, mesh):
    from torchtitan.distributed.context_parallel import apply_cp_to_forward

    apply_cp_to_forward(modules, mesh)
    for module in modules:
        module.forward = partial(_attend, module.forward, mesh)


def _block_forward(block, x, attention_masks, positions=None):
    residual = x.float()
    norm = block.attention_norm(residual).to(block.attention_norm.weight.dtype)
    residual = residual + block.attention(norm, attention_masks, positions).float()
    norm = block.ffn_norm(residual).to(block.ffn_norm.weight.dtype)
    return residual + block.feed_forward(norm).float()


def _head_forward(head, x):
    with torch.autocast(device_type="neuron", enabled=False):
        return F.linear(x.float(), head.weight.float(), None if head.bias is None else head.bias.float())


def _compile_ffns(model, config):
    from torchtitan.distributed.compile import apply_compile

    apply_compile(model, config, regions=[block.feed_forward for block in model.layers.values()])


def parallelize_dense_ring(parallelize_fn, model, **kwargs):
    """Bind the precision policy to this model before TorchTitan wraps it for TP, AC and FSDP."""
    from torchtitan.models.qwen3 import parallelize

    for block in model.layers.values():
        block.forward = MethodType(_block_forward, block)
    model.lm_head.forward = MethodType(_head_forward, model.lm_head)
    with (
        patch.object(parallelize, "apply_cp_to_forward", _apply_cp),
        patch.object(parallelize, "apply_compile", _compile_ffns),
    ):
        return parallelize_fn(model, **kwargs)
