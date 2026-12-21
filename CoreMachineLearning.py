import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CoreMachineLearningLayer(nn.Module):
    def __init__(self, input_dim: int, d_state: int = 64, dynamics_dim: int = None):
        super(CoreMachineLearningLayer, self).__init__()
        self.input_dim = input_dim
        self.d_state = d_state
        self.dynamics_dim = int(dynamics_dim) if dynamics_dim else int(input_dim)

        # Initialize Continuous State Matrix A using HiPPO Matrix (Formula 22)
        A_hippo = self._make_hippo_matrix(d_state)
        self.register_buffer('A', A_hippo)

        # 2. Learnable Input Projection Matrix B and Output Projection Matrix C
        self.B_proj = nn.Linear(input_dim, d_state, bias=False)
        self.C_proj = nn.Linear(d_state, input_dim, bias=False)  # Maps state back to feature space

        # 3. Dynamic Step-Size Projection Delta_t 
        # Note: input_dim * 2 because we concatenate x_t and g_weights [input_dim + input_dim]
        self.delta_proj = nn.Linear(self.dynamics_dim * 2, d_state)

        # 4. Regression Head (Formula 25): p_hat_{t+1} = W_r * y_t + b_r
        self.regression_head = nn.Linear(input_dim, 1)

    def _make_hippo_matrix(self, N: int) -> torch.Tensor:
        A = torch.zeros(N, N)
        for n in range(N):
            for k in range(N):
                if n > k:
                    A[n, k] = -math.sqrt(2 * n + 1) * math.sqrt(2 * k + 1)
                elif n == k:
                    A[n, k] = -(n + 1)
                else:
                    A[n, k] = 0.0
        return A

    def zoh_discretize(self, delta_t: torch.Tensor, B_t: torch.Tensor):
        delta_A = delta_t.unsqueeze(-1) * self.A.unsqueeze(0)  
        A_bar_t = torch.linalg.matrix_exp(delta_A)             
        B_bar_t = delta_t * B_t

        return A_bar_t, B_bar_t

    def forward(self, O: torch.Tensor, g_weights: torch.Tensor,
                delta_input: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, input_dim = O.shape
        
        # Initialize latent state vector h_0 = 0 [Batch, d_state]
        h_t = torch.zeros(batch_size, self.d_state, device=O.device)
        y_outputs = []

        for t in range(seq_len):
            x_t = O[:, t, :]  
            x_gated = x_t

           
            g_step = g_weights[:, t, :] if g_weights.dim() == 3 else g_weights

            # 2. Derive dynamic step-size Delta_t from [steady signal, gate on that signal]. Sentiment is left out here on purpose: a noisy sentiment vector inside delta_t shifts the state decay exp(delta_t * A) and amplifies next-day error.
            d_t = delta_input[:, t, :] if delta_input is not None else x_t
            d_t = d_t[..., : self.dynamics_dim]
            g_dyn = g_step[..., : self.dynamics_dim]
            step_input = torch.cat([d_t, g_dyn], dim=-1)
            delta_t = F.softplus(self.delta_proj(step_input))  # [Batch, d_state]

            # 3. Compute B_t using gated features
            B_t = self.B_proj(x_gated)  # [Batch, d_state]

            # 4. ZOH Discretization (Formulas 20 & 21)
            A_bar_t, B_bar_t = self.zoh_discretize(delta_t, B_t)

            # 5. Formula (23) State Equation: h_t = A_bar_t * h_{t-1} + B_bar_t
            h_t = torch.bmm(A_bar_t, h_t.unsqueeze(-1)).squeeze(-1) + B_bar_t

            # 6. Formula (24) Output Equation: y_t = C_bar_t * h_t
            y_t = self.C_proj(h_t)
            y_outputs.append(y_t)

        y_seq = torch.stack(y_outputs, dim=1)
        y_last = y_seq[:, -1, :]

        # 7. Formula (25) Next-step price prediction
        p_hat = self.regression_head(y_last)

        return p_hat, y_seq