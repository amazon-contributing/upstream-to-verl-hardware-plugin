# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.tensor import DeviceMesh, DTensor, Shard

from verl_hardware_plugin.accelerators.neuron.engines import checkpoint_inputs as ci
from verl_hardware_plugin.accelerators.neuron.engines.config import NeuronTorchtitanEngineConfig


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.5, 1.5, width))

    def forward(self, hidden, bias):
        return torch.sin(hidden * self.scale + bias)


def _record_restore(seen, saved):
    if isinstance(saved, ci._HostInput):
        seen.append((tuple(saved.data.shape), saved.data.device.type))
    return ci_restore(saved)


ci_restore = ci._restore


@pytest.mark.parametrize("batch,seq,width,interval", [(1, 11, 8, 2), (2, 5, 12, 1)])
def test_checkpoint_input_round_trip(batch, seq, width, interval):
    h = torch.linspace(-1, 1, batch * seq * width).reshape(batch, seq, width)
    bias = torch.linspace(0.01, 0.2, width)

    def run(offload):
        layers = nn.ModuleList(checkpoint_wrapper(_Block(width)) for _ in range(4))
        if offload:
            ci.offload_checkpoint_inputs(layers, interval)
        x = h.clone().requires_grad_()
        b = bias.clone().requires_grad_()
        seen = []
        with patch.object(ci, "_restore", partial(_record_restore, seen)):
            out = x
            for layer in layers:
                out = layer(out, b)
            out.sum().backward()
        assert len(seen) == (4 // interval if offload else 0)
        assert all(size == tuple(h.shape) and device == "cpu" for size, device in seen)
        return [out, x.grad, b.grad, *(p.grad for p in layers.parameters())]

    for candidate, control in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(candidate, control, rtol=0, atol=0)


class _Elementwise(nn.Module):
    def forward(self, x):
        return x.sin() * x


def _shard_worker(rank, rendezvous):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        results = []
        for enabled in (False, True):
            layer = checkpoint_wrapper(_Elementwise())
            if enabled:
                ci.offload_checkpoint_inputs([layer], 1)
            # The offset and uneven shard make the two ranks' data and local shapes distinct.
            values = torch.arange(15).view(5, 3).float().chunk(2)[rank].clone().requires_grad_()
            distributed = DTensor.from_local(
                values, mesh, [Shard(0)], run_check=False, shape=torch.Size([5, 3]), stride=(3, 1)
            )
            seen = []
            with patch.object(ci, "_restore", partial(_record_restore, seen)):
                out = layer(distributed)
                out.to_local().sum().backward()
            assert seen == ([(tuple(values.shape), "cpu")] if enabled else [])
            assert out.placements == (Shard(0),)
            results.append((out.to_local(), values.grad))
        for candidate, control in zip(*results, strict=True):
            torch.testing.assert_close(candidate, control, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_hidden_storage_lifetime_before_backward():
    from torch.multiprocessing.reductions import StorageWeakRef

    def run(offload):
        x = torch.linspace(-1, 1, 32, requires_grad=True)
        layer = checkpoint_wrapper(_Elementwise())
        if offload:
            ci.offload_checkpoint_inputs([layer], 1)
        hidden = x + 0.5
        storage = StorageWeakRef(hidden.untyped_storage())
        out = layer(hidden)
        del hidden
        assert storage.expired() is offload
        out.sum().backward()
        assert storage.expired()
        return out.detach(), x.grad

    for candidate, control in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(candidate, control, rtol=0, atol=0)


def test_only_local_dtensor_shards_are_saved(tmp_path):
    torch.multiprocessing.spawn(_shard_worker, args=((tmp_path / "mesh").as_uri(),), nprocs=2, join=True)


def test_forward_only_and_unsupported_layout_use_normal_checkpoint():
    layer = checkpoint_wrapper(_Elementwise())
    ci.offload_checkpoint_inputs([layer], 1)
    seen = []
    with patch.object(ci, "_restore", partial(_record_restore, seen)):
        x = torch.randn(3, 4, requires_grad=True)
        with torch.no_grad():
            torch.testing.assert_close(layer(x), x.sin() * x)
        layer(x.t()).sum().backward()
    assert x.grad is not None and seen == []


def test_offload_requires_full_checkpoint():
    with pytest.raises(ValueError, match="activation_checkpoint=full"):
        NeuronTorchtitanEngineConfig(activation_checkpoint="none", checkpoint_input_offload_interval=2)
    with pytest.raises(ValueError, match="non-reentrant"):
        ci.offload_checkpoint_inputs([nn.Identity()], 1)
