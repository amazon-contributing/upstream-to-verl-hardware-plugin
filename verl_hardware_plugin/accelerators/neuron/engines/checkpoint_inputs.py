# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep selected full-checkpoint inputs on CPU until backward recomputes the block."""

from dataclasses import dataclass
from functools import wraps

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, CheckpointWrapper
from torch.distributed.tensor import DTensor


@dataclass
class _HostInput:
    data: torch.Tensor
    device: torch.device
    mesh: object | None
    placements: tuple | None
    shape: torch.Size
    stride: tuple[int, ...]


def _offload_at_checkpoint(checkpoint_fn):
    @wraps(checkpoint_fn)
    def call(function, *args, **kwargs):
        if not torch.is_grad_enabled() or not args or not isinstance(args[0], torch.Tensor):
            return checkpoint_fn(function, *args, **kwargs)

        hidden = args[0]
        local = hidden.to_local() if isinstance(hidden, DTensor) else hidden
        if type(local) is not torch.Tensor or local.layout != torch.strided or not local.is_contiguous():
            return checkpoint_fn(function, *args, **kwargs)
        if not local.is_floating_point() or not local.numel():
            return checkpoint_fn(function, *args, **kwargs)

        # Capture only an identity in the hooks: retaining hidden or its local shard would keep HBM live.
        key = id(hidden)

        def pack(tensor):
            if id(tensor) != key:
                return tensor.detach()
            distributed = isinstance(tensor, DTensor)
            shard = tensor.to_local() if distributed else tensor
            return _HostInput(
                shard.detach().to(device="cpu", copy=True),
                shard.device,
                tensor.device_mesh if distributed else None,
                tensor.placements if distributed else None,
                tensor.shape,
                tensor.stride(),
            )

        with torch.autograd.graph.saved_tensors_hooks(pack, _restore):
            return checkpoint_fn(function, *args, **kwargs)

    return call


def _restore(saved):
    if not isinstance(saved, _HostInput):
        return saved
    local = saved.data.to(device=saved.device, copy=True)
    if saved.mesh is None:
        return local
    return DTensor.from_local(
        local,
        device_mesh=saved.mesh,
        placements=saved.placements,
        run_check=False,
        shape=saved.shape,
        stride=saved.stride,
    )


def offload_checkpoint_inputs(layers, interval):
    """Offload the saved hidden input of every Nth block, counting from one."""
    selected = [layer for i, layer in enumerate(layers, start=1) if i % interval == 0]
    if not selected:
        raise ValueError("checkpoint_input_offload_interval exceeds the number of transformer layers")
    if not all(
        isinstance(layer, CheckpointWrapper) and layer.checkpoint_impl == CheckpointImpl.NO_REENTRANT
        for layer in selected
    ):
        raise ValueError("Checkpoint input offload requires non-reentrant full-checkpoint transformer layers")
    for layer in selected:
        layer.checkpoint_fn = _offload_at_checkpoint(layer.checkpoint_fn)
