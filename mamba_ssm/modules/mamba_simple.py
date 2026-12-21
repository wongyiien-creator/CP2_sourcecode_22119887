"""Selective state-space (Mamba-1) block, implemented in plain PyTorch.

Same public interface as ``mamba_ssm.modules.mamba_simple.Mamba``: an input
projection, a depthwise short convolution, the selective scan, a gating branch
and an output projection.  The recurrence

    h_t = exp(dt_t * A) * h_{t-1} + dt_t * x_t * B_t
    y_t = h_t @ C_t + D * x_t

is evaluated with a Python loop over the sequence, which is exact but not fused.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
        )

        # dt, B and C are produced from the current input: this is the
        # "selective" part of the mechanism.
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * self.d_state, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A is kept in log space and multiplied by -1 on use, so it stays negative
        # (stable decay) while remaining an unconstrained parameter.
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

        self._init_dt(dt_min, dt_max, dt_init_floor)

    def _init_dt(self, dt_min, dt_max, dt_init_floor):
        # Same trick as upstream: bias such that softplus(bias) is uniform in
        # [dt_min, dt_max].
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def _selective_scan(self, x):
        """x: [batch, seqlen, d_inner] -> [batch, seqlen, d_inner]."""
        batch, seqlen, d_inner = x.shape

        A = -torch.exp(self.A_log)  # [d_inner, d_state]
        dt_raw, B, C = torch.split(
            self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt_raw))  # [batch, seqlen, d_inner]

        h = x.new_zeros(batch, d_inner, self.d_state)
        outputs = []
        for t in range(seqlen):
            dt_t = dt[:, t].unsqueeze(-1)  # [batch, d_inner, 1]
            x_t = x[:, t].unsqueeze(-1)  # [batch, d_inner, 1]
            B_t = B[:, t].unsqueeze(1)  # [batch, 1, d_state]
            C_t = C[:, t].unsqueeze(1)  # [batch, 1, d_state]

            h = h * torch.exp(dt_t * A) + (dt_t * x_t) * B_t
            outputs.append((h * C_t).sum(-1) + self.D * x[:, t])

        return torch.stack(outputs, dim=1)

    def forward(self, hidden_states, inference_params=None):
        batch, seqlen, _ = hidden_states.shape

        xz = self.in_proj(hidden_states)  # [batch, seqlen, 2 * d_inner]
        x, z = xz.chunk(2, dim=-1)

        x = x.transpose(1, 2)  # [batch, d_inner, seqlen]
        x = self.conv1d(x)[:, :, :seqlen]
        x = F.silu(x.transpose(1, 2))

        y = self._selective_scan(x)
        y = y * F.silu(z)

        return self.out_proj(y)
