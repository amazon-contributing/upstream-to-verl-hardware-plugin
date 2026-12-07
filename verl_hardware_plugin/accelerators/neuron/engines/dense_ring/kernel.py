# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Load process-private copies of the two patched NKI Library sources on first use."""

import atexit
import hashlib
import importlib.util
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory


def _load_copy(module, directory):
    name = module.__package__ + "._verl_" + module.__name__.rsplit(".", 1)[1]
    spec = importlib.util.spec_from_file_location(name, directory / Path(module.__file__).name)
    patched = importlib.util.module_from_spec(spec)
    sys.modules[name] = patched  # NKI resolves kernel annotations using the defining module.
    spec.loader.exec_module(patched)
    return patched


@cache
def load_ring_kernel():
    from nkilib.core.attention import attention_cte
    from nkilib.experimental.attention import ring_attention_fwd
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    # NKI traces Python source lazily. Keep the private modules' files until process exit.
    temporary = TemporaryDirectory(prefix="verl-neuron-ring-")
    atexit.register(temporary.cleanup)
    directory = Path(temporary.name)
    for module, digest in (
        (attention_cte, "af31e30de58fe6f73e0d972ce97db9fcbc5a8b050aaa4600bc34f17ee8fd2005"),
        (ring_attention_fwd, "d7e4e5ad58fede4dbcd1b7b79d5a8c704905b995a490911c9978f14dfc7f8bc1"),
    ):
        path = Path(module.__file__)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"dense_ring_attention requires the pinned SDK 2.34 NKI source for {path.name}")
        (directory / path.name).write_bytes(data)
    subprocess.run(
        ["git", "apply", "--no-index", str(Path(__file__).with_name("sdk-2.34.patch"))], cwd=directory, check=True
    )
    ring = _load_copy(ring_attention_fwd, directory)
    ring.attention_cte = _load_copy(attention_cte, directory).attention_cte
    return wrap_nki(ring.ring_attention_spmd_fwd)[(int(get_logical_neuron_cores()),)]
