import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from CoreMachineLearning import CoreMachineLearningLayer
from DynamicFeatureGating import DynamicFeatureGatingFusion
from Testing import Testing

STATE = {}


def init_worker(payload):
    """Pool initializer: 1 torch thread per worker keeps N workers on N cores."""
    torch.set_num_threads(max(1, int(os.environ.get("SWEEP_THREADS", "1"))))
    STATE.clear()
    STATE.update(payload)


def build_layers(dims, seed, with_semantic):
    """Fresh, seeded layer set. Both arms of run i start from the same seed stream."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sent_dim = int(dims["sent"]) if with_semantic else 0
    total = int(dims["macro"]) + int(dims["market"]) + sent_dim
    # macro + market is the steady block: it drives delta_t, sentiment does not.
    dynamics_dim = int(dims["macro"]) + int(dims["market"])
    return [
        DynamicFeatureGatingFusion(feature_dim=total, hidden_dim=32, semantic_dim=sent_dim),
        CoreMachineLearningLayer(input_dim=total, d_state=32, dynamics_dim=dynamics_dim),
        nn.Linear(int(dims["market"]), total),
        nn.Linear(int(dims["macro"]) + sent_dim, total),
    ]


def _delta_source(data, split):
    """The non-semantic macro+market window that feeds delta_t."""
    return torch.cat([data[f"x_macro_{split}"], data[f"x_market_{split}"]], dim=-1)


def train_layers(layers, data, epochs, with_semantic, verbose=False):
    """One full training pass over the train windows, then .eval() for scoring."""
    fusion_l, ssm_l, proj_m, proj_c = layers
    x_macro_train = data["x_macro_train"]
    x_market_train = data["x_market_train"]
    y_train = data["y_train"]
    sent_train = data["x_sent_train"] if with_semantic else None

    optimizer = optim.AdamW(
        list(ssm_l.parameters())
        + list(fusion_l.parameters())
        + list(proj_m.parameters())
        + list(proj_c.parameters()),
        lr=1e-3,
    )
    criterion = nn.MSELoss()
    delta_train = _delta_source(data, "train")
    loss = None

    for epoch in range(epochs):
        fusion_l.train()
        ssm_l.train()
        proj_m.train()
        proj_c.train()
        optimizer.zero_grad()

        h_t = proj_m(x_market_train)
        if sent_train is not None:
            h_c = proj_c(torch.cat([x_macro_train, sent_train], dim=-1))
            O, g = fusion_l(x_macro_train, x_market_train, sent_train, h_t, h_c)
        else:
            h_c = proj_c(x_macro_train)
            O, g = fusion_l(x_macro_train, x_market_train, h_t=h_t, h_c=h_c)

        p_hat, _ = ssm_l(O, g, delta_input=delta_train)
        loss = criterion(p_hat.reshape(-1), y_train.reshape(-1))
        # Targeted L2 on the semantic bottleneck only; the rest of the model keeps
        # plain AdamW. This keeps the extra semantic weights small on ~584 windows.
        sem_l2 = fusion_l.semantic_l2()
        if sem_l2 is not None:
            loss = loss + 1e-3 * sem_l2
        loss.backward()
        optimizer.step()

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} | Training Loss: {loss.item():.4f}")

    for module in layers:
        module.eval()
    return float(loss.item())


def evaluate(layers, data, with_semantic):
    """Score one trained model ONCE on the fixed test split."""
    fusion_l, ssm_l, proj_m, proj_c = layers
    metrics = Testing().evaluate_model(
        fusion_l,
        ssm_l,
        proj_m,
        proj_c,
        data["x_macro_test"],
        data["x_market_test"],
        data["x_sent_test"] if with_semantic else None,
        data["y_test"].numpy(),
    )
    return {name: float(value) for name, value in metrics.items()}


def sweep_task(task):
    """Train one (seed, arm) pair from scratch and score it once.

    task = (seed, arm_key, verbose, keep_state); keep_state returns the trained weights
    so a parent process can reuse that model (gating inspection, benchmark suite).
    """
    seed, arm_key, verbose, keep_state = task
    with_semantic = arm_key == "with_semantic"
    layers = build_layers(STATE["dims"], seed, with_semantic)
    loss = train_layers(
        layers, STATE["data"], STATE["epochs"], with_semantic, verbose=verbose
    )
    result = {
        "seed": seed,
        "arm": arm_key,
        "loss": loss,
        "metrics": evaluate(layers, STATE["data"], with_semantic),
    }
    if keep_state:
        result["state"] = [module.state_dict() for module in layers]
    return result


def _stack_streams(x_macro, x_market, x_sentiment):
    """Concatenate [macro | market | sentiment], the fusion layer's input order."""
    parts = [x_macro, x_market]
    if x_sentiment is not None:
        parts.append(x_sentiment)
    return torch.cat(parts, dim=-1)


def train_core_only(layers, data, epochs, with_semantic, verbose=False):
    _, ssm_l, _, _ = layers

    optimizer = optim.AdamW(ssm_l.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    loss = None

    for epoch in range(epochs):
        ssm_l.train()
        optimizer.zero_grad()

        Z = _stack_streams(
            data["x_macro_train"],
            data["x_market_train"],
            data["x_sent_train"] if with_semantic else None,
        )
        gate = torch.ones(Z.shape[0], Z.shape[-1], dtype=Z.dtype, device=Z.device)
        p_hat, _ = ssm_l(Z, gate, delta_input=_delta_source(data, "train"))
        loss = criterion(p_hat.reshape(-1), data["y_train"].reshape(-1))
        loss.backward()
        optimizer.step()

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} | Training Loss: {loss.item():.4f}")

    for module in layers:
        module.eval()
    return float(loss.item())


def evaluate_core_only(layers, data, with_semantic):
    """Score the gate-free core model ONCE on the same fixed test split."""
    _, ssm_l, _, _ = layers
    metrics = Testing().evaluate_core_only_model(
        ssm_l,
        data["x_macro_test"],
        data["x_market_test"],
        data["x_sent_test"] if with_semantic else None,
        data["y_test"].numpy(),
    )
    return {name: float(value) for name, value in metrics.items()}


def _fuse_with_fixed_gate(h_t, h_c, Z, gate_value=0.5):
    gate = torch.full(
        (Z.shape[0], Z.shape[-1]), float(gate_value), dtype=Z.dtype, device=Z.device
    )
    O = (float(gate_value) * h_t) + ((1.0 - float(gate_value)) * h_c) + Z
    return O, gate


def _fused_inputs(layers, data, split, with_semantic, mode, gate_value=0.5):
    """Build the SSM input (O, gate) for one ablation arm on one split."""
    fusion_l, ssm_l, proj_m, proj_c = layers
    x_macro = data[f"x_macro_{split}"]
    x_market = data[f"x_market_{split}"]
    x_sent = data[f"x_sent_{split}"] if with_semantic else None
    Z = _stack_streams(x_macro, x_market, x_sent)
    h_t = proj_m(x_market)
    h_c = proj_c(torch.cat([x_macro, x_sent], dim=-1) if x_sent is not None else x_macro)

    if mode == "learned":
        O, gate = fusion_l(x_macro, x_market, x_sent, h_t, h_c)
    elif mode == "fixed":
        O, gate = _fuse_with_fixed_gate(h_t, h_c, Z, gate_value)
    else:
        O = Z
        gate = torch.ones(Z.shape[0], Z.shape[-1], dtype=Z.dtype, device=Z.device)
    return O, gate


def train_fusion_fixed_gate(layers, data, epochs, with_semantic, verbose=False,
                            gate_value=0.5):
    fusion_l, ssm_l, proj_m, proj_c = layers

    optimizer = optim.AdamW(
        list(ssm_l.parameters()) + list(proj_m.parameters()) + list(proj_c.parameters()),
        lr=1e-3,
    )
    criterion = nn.MSELoss()
    loss = None

    for epoch in range(epochs):
        fusion_l.eval()
        ssm_l.train()
        proj_m.train()
        proj_c.train()
        optimizer.zero_grad()

        O, gate = _fused_inputs(layers, data, "train", with_semantic, "fixed", gate_value)
        p_hat, _ = ssm_l(O, gate, delta_input=_delta_source(data, "train"))
        loss = criterion(p_hat.reshape(-1), data["y_train"].reshape(-1))
        sem_l2 = fusion_l.semantic_l2()
        if sem_l2 is not None:
            loss = loss + 1e-3 * sem_l2
        loss.backward()
        optimizer.step()

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} | Training Loss: {loss.item():.4f}")

    for module in layers:
        module.eval()
    return float(loss.item())


def evaluate_fixed_gate(layers, data, with_semantic, gate_value=0.5):
    """Score the fixed-gate arm ONCE on the same fixed test split."""
    metrics = Testing().evaluate_fixed_gate_model(
        layers[1],
        layers[2],
        layers[3],
        data["x_macro_test"],
        data["x_market_test"],
        data["x_sent_test"] if with_semantic else None,
        data["y_test"].numpy(),
        gate_value=gate_value,
    )
    return {name: float(value) for name, value in metrics.items()}


def gating_diagnostics(layers, data, with_semantic, mode="learned", gate_value=0.5,
                       split="test"):
    fusion_l, ssm_l, proj_m, proj_c = layers
    for module in layers:
        module.eval()

    with torch.no_grad():
        O, gate = _fused_inputs(layers, data, split, with_semantic, mode, gate_value)
        delta_src = _delta_source(data, split)
        deltas = []
        for t in range(O.shape[1]):
            # Learned fusion returns a per-step gate; ablation arms return one vector.
            g_step = gate[:, t, :] if gate.dim() == 3 else gate
            d_t = delta_src[:, t, :ssm_l.dynamics_dim]
            g_dyn = g_step[..., :ssm_l.dynamics_dim]
            step = torch.cat([d_t, g_dyn], dim=-1)
            deltas.append(torch.nn.functional.softplus(ssm_l.delta_proj(step)))
        delta = torch.stack(deltas, dim=1)
        raw = _stack_streams(
            data[f"x_macro_{split}"],
            data[f"x_market_{split}"],
            data[f"x_sent_{split}"] if with_semantic else None,
        )

    g = gate.detach()
    return {
        "gate_mean": float(g.mean()),
        "gate_sd": float(g.std()),
        "gate_min": float(g.min()),
        "gate_max": float(g.max()),
        "o_rms": float(O.pow(2).mean().sqrt()),
        "raw_rms": float(raw.pow(2).mean().sqrt()),
        "delta_mean": float(delta.mean()),
        "delta_max": float(delta.max()),
    }
