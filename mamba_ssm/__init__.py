"""Pure-PyTorch stand-in for the CUDA-only ``mamba_ssm`` package.

The upstream ``mamba-ssm`` package ships Triton/CUDA kernels and cannot be
installed on this machine, so editors report
``Import "mamba_ssm" could not be resolved`` for every file that imports it.

This package exposes the same public import paths and implements the selective
state-space scan with plain PyTorch operations.  It runs on CPU (and on GPU,
just slower than the fused kernels), so model code depending on ``mamba_ssm``
imports and runs here.

If you later move to a CUDA machine and install the real ``mamba-ssm`` package,
delete this directory so the fused upstream implementation is used instead.
"""

from .modules.mamba_simple import Mamba
from .modules.mamba2 import Mamba2

__version__ = "0.0.0+cpu-fallback"
__all__ = ["Mamba", "Mamba2"]
