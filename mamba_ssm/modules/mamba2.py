"""Mamba-2 block for the CPU fallback package.

Upstream Mamba-2 uses a multi-head structured state-space (SSD) kernel.  This
fallback reuses the single-head selective scan from :mod:`mamba_simple` and
accepts the same constructor arguments, so code written against
``mamba_ssm.modules.mamba2.Mamba2`` runs here unchanged.  It is an
approximation of the SSD kernel, not a bit-exact replacement.
"""

import torch.nn as nn

from .mamba_simple import Mamba


class Mamba2(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        ngroups=1,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.headdim = headdim
        self.ngroups = ngroups

        self.core = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
        )

        if conv_init is not None:
            nn.init.constant_(self.core.conv1d.weight, conv_init)

    def forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
        return self.core(u)
