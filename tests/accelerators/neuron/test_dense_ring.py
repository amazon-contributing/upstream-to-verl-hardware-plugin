# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Run under torchrun with two or four Trainium ranks to exercise the native CP forward and backward."""

import os
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("length, causal", [(128, False), (10368, True)])
def test_stock_dispatch_for_unsupported_attention(length, causal):
    torch = pytest.importorskip("torch")

    from verl_hardware_plugin.accelerators.neuron.engines.dense_ring import _attend

    x = torch.empty(1, length, 2, 128, dtype=torch.bfloat16, device="meta")
    stock = Mock()
    assert _attend(stock, None, x, x, x, is_causal=causal) is stock.return_value
    stock.assert_called_once_with(x, x, x, attention_masks=None, scale=None, enable_gqa=False, is_causal=causal)


@pytest.fixture(scope="module")
def cp_mesh():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.experimental._context_parallel._attention import _cp_options

    from verl.utils.distributed import initialize_global_process_group

    initialize_global_process_group()
    load_balance = _cp_options.enable_load_balance
    try:
        size = dist.get_world_size()
        if size not in (2, 4):
            pytest.skip("use torchrun --nproc-per-node=2 or 4")
        _cp_options.enable_load_balance = False
        yield init_device_mesh("neuron", (size,), mesh_dim_names=("cp",))
    finally:
        _cp_options.enable_load_balance = load_balance
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("RUN_NEURON_HARDWARE_TESTS") != "1", reason="requires Trainium ranks")
@pytest.mark.parametrize("length", [512, 2048, 4096])
def test_dense_ring_matches_cp1(length, cp_mesh):
    import torch
    import torch.distributed as dist
    from torchtitan.models.common.attention import ScaledDotProductAttention

    from verl_hardware_plugin.accelerators.neuron.engines.dense_ring import _apply_cp, load_ring_kernel

    size, rank = cp_mesh.size(), cp_mesh.get_local_rank()
    gen = torch.Generator().manual_seed(817)
    q, k, v, dy = [torch.randn(1, length, h, 128, generator=gen).bfloat16() for h in (8, 2, 2, 8)]
    attention = ScaledDotProductAttention(config=None)

    def evaluate(region):
        args = [x[:, region].contiguous().to("neuron").requires_grad_() for x in (q, k, v)]
        out = attention(*args, enable_gqa=True, is_causal=True)
        gradients = torch.autograd.grad(out, args, dy[:, region].contiguous().to("neuron"))
        return [x.detach().float().cpu() for x in (out, *gradients)]

    full = evaluate(slice(None))
    _apply_cp([attention], cp_mesh)
    previous = load_ring_kernel.cache_info()
    local = evaluate(slice(rank * (length // size), (rank + 1) * (length // size)))
    assert previous != load_ring_kernel.cache_info(), "SDK fallback bypassed the two-pass kernel"
    gathered = [None] * size
    dist.all_gather_object(gathered, local)
    for name, reference, blocks in zip(("output", "dQ", "dK", "dV"), full, zip(*gathered, strict=True), strict=True):
        relative_l2 = (torch.cat(blocks, dim=1) - reference).norm() / reference.norm()
        assert relative_l2.item() < 0.002, f"{name} relative L2 {relative_l2.item():.6f} at CP{size}"
