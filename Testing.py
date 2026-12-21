import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from layers.Transformer_EncDec import Encoder as TransformerEncoder, EncoderLayer as TransformerEncoderLayer, Decoder, DecoderLayer
from layers.Mamba_EncDec import Encoder as MambaEncoder, EncoderLayer as MambaEncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding
import numpy as np
from layers.Mamba_EncDec import Encoder, EncoderLayer
from layers.Embed import DataEmbedding_inverted
from DynamicFeatureGating import DynamicFeatureGatingFusion
import re

# https://github.com/wzhwzhwzh0921/S-D-Mamba/blob/main/model/Transformer.py
class GatedBaseline(nn.Module):
    """A standalone backbone fed with the DynamicFeatureGating fusion output.

    The hybrid model's first stage is: project each stream, gate them
    (O = g*h_t + (1-g)*h_c + Z, see DynamicFeatureGatingFusion) and then model the fused
    sequence. Wrapping a baseline in this class keeps its backbone untouched and only puts
    the same gating stage in front of it, so "backbone" vs "backbone + DFG" isolates the
    effect of the gating rather than mixing it with a different architecture.
    """

    def __init__(self, backbone, macro_dim, market_dim, sentiment_dim=0, hidden_dim=32):
        super().__init__()
        self.macro_dim = int(macro_dim)
        self.market_dim = int(market_dim)
        self.sentiment_dim = int(sentiment_dim)
        total_dim = self.macro_dim + self.market_dim + self.sentiment_dim
        self.total_dim = total_dim

        self.proj_market = nn.Linear(self.market_dim, total_dim)
        self.proj_context = nn.Linear(self.macro_dim + self.sentiment_dim, total_dim)
        self.fusion = DynamicFeatureGatingFusion(
            feature_dim=total_dim, hidden_dim=hidden_dim, semantic_dim=self.sentiment_dim
        )
        self.backbone = backbone

    def forward(self, x):
        x_macro = x[..., : self.macro_dim]
        x_market = x[..., self.macro_dim : self.macro_dim + self.market_dim]
        x_sent = x[..., self.macro_dim + self.market_dim :]

        h_t = self.proj_market(x_market)
        h_c = self.proj_context(
            torch.cat([x_macro, x_sent], dim=-1) if self.sentiment_dim else x_macro
        )
        if self.sentiment_dim:
            fused, _ = self.fusion(x_macro, x_market, x_sent, h_t, h_c)
        else:
            empty = torch.zeros(
                x.shape[0], x.shape[1], 0, dtype=x.dtype, device=x.device
            )
            fused, _ = self.fusion(x_macro, x_market, empty, h_t, h_c)
        return self.backbone(fused)


class Testing(nn.Module):
    def __init__(self):
        pass

    def evaluate_model(self, fusion_layer, ssm_layer, proj_market, proj_context, x_macro, x_market, x_sentiment, y_true):
        fusion_layer.eval()
        ssm_layer.eval()
        proj_market.eval()
        proj_context.eval()

        with torch.no_grad():
            test_h_t = proj_market(x_market)

            if x_sentiment is not None:
                test_h_c = proj_context(torch.cat([x_macro, x_sentiment], dim=-1))
                test_O, test_g = fusion_layer(x_macro, x_market, x_sentiment, test_h_t, test_h_c)
            else:
                # Ablation path (Macro + Market only)
                test_h_c = proj_context(x_macro)
                test_O, test_g = fusion_layer(x_macro, x_market, h_t=test_h_t, h_c=test_h_c)

            # Step size is driven by the macro+market block only, so sentiment cannot
            # change delta_t even though it is present in the fused features.
            test_delta = torch.cat([x_macro, x_market], dim=-1)
            test_p_hat, _ = ssm_layer(test_O, test_g, delta_input=test_delta)

        preds = test_p_hat.view(-1).detach().cpu().numpy()
        targets = np.asarray(y_true, dtype=np.float32).reshape(-1)[:len(preds)]

        if len(preds) != len(targets):
            raise ValueError(
                f"prediction/target misalignment: {len(preds)} predictions vs {len(targets)} targets"
            )

        return self._regression_metrics(preds, targets)

    @staticmethod
    def no_skill_baselines(y_train, y_test):
        """Error of two trivial predictors, so every model has a reference score.

        The target is a raw one-day percentage return, so RMSE and MAE are in
        percentage points (about 0.85 for this data set), not a standardised unit.
        A model that cannot beat 'predict the train mean' has found no usable signal,
        whatever its RMSE or MAE looks like.
        """
        ytr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        yte = np.asarray(y_test, dtype=np.float64).reshape(-1)
        train_mean = float(ytr.mean())
        return {
            "train_mean": train_mean,
            "train_std": float(ytr.std()),
            "test_std": float(yte.std()),
            "rmse_mean_predictor": float(np.sqrt(np.mean((yte - train_mean) ** 2))),
            "rmse_zero_predictor": float(np.sqrt(np.mean(yte ** 2))),
            "mae_mean_predictor": float(np.mean(np.abs(yte - train_mean))),
            "mae_zero_predictor": float(np.mean(np.abs(yte))),
        }

    @staticmethod
    def _regression_metrics(preds, targets):
        """Regression scores shared by the hybrid and the gate-free evaluators."""
        # Calculate regression performance metrics (MSE, RMSE, MAE, SMAPE)
        mse = np.mean((preds - targets) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(preds - targets))
        denom = (np.abs(targets) + np.abs(preds)) / 2.0
        smape = np.mean(np.where(denom < 1e-8, 0.0, np.abs(targets - preds) / (denom + 1e-8))) * 100
        directional_acc = np.mean((np.sign(preds) == np.sign(targets))) * 100

        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "smape": smape,
            "directional_accuracy": directional_acc
        }

    def evaluate_core_only_model(self, ssm_layer, x_macro, x_market, x_sentiment, y_true):
        """CoreMachineLearningLayer on its own: no fusion gate and no residual blend.

        The three streams are concatenated in the same order the fusion layer uses and the
        per-channel gate is fixed at 1.0, so the only missing component is the learned
        DynamicFeatureGating stage itself.
        """
        ssm_layer.eval()
        parts = [x_macro, x_market]
        if x_sentiment is not None:
            parts.append(x_sentiment)
        Z = torch.cat(parts, dim=-1)

        with torch.no_grad():
            gate = torch.ones(Z.shape[0], Z.shape[-1], dtype=Z.dtype, device=Z.device)
            p_hat, _ = ssm_layer(Z, gate, delta_input=torch.cat([x_macro, x_market], dim=-1))

        preds = p_hat.view(-1).detach().cpu().numpy()
        targets = np.asarray(y_true, dtype=np.float32).reshape(-1)[:len(preds)]

        if len(preds) != len(targets):
            raise ValueError(
                f"prediction/target misalignment: {len(preds)} predictions vs {len(targets)} targets"
            )

        return self._regression_metrics(preds, targets)

    def evaluate_fixed_gate_model(self, ssm_layer, proj_market, proj_context, x_macro,
                                  x_market, x_sentiment, y_true, gate_value=0.5):
        """Same fused representation as the gated model, with a constant gate.

        This is the control arm for the gating ablation: the stream projections and the
        SSM are identical to the gated model, the only missing part is the learned
        per-channel gate, which is pinned at its initialisation value here.
        """
        ssm_layer.eval()
        proj_market.eval()
        proj_context.eval()

        parts = [x_macro, x_market]
        if x_sentiment is not None:
            parts.append(x_sentiment)
        Z = torch.cat(parts, dim=-1)

        with torch.no_grad():
            h_t = proj_market(x_market)
            h_c = proj_context(
                torch.cat([x_macro, x_sentiment], dim=-1)
                if x_sentiment is not None
                else x_macro
            )
            gate = torch.full(
                (Z.shape[0], Z.shape[-1]), float(gate_value),
                dtype=Z.dtype, device=Z.device,
            )
            O = (float(gate_value) * h_t) + ((1.0 - float(gate_value)) * h_c) + Z
            p_hat, _ = ssm_layer(
                O, gate, delta_input=torch.cat([x_macro, x_market], dim=-1)
            )

        preds = p_hat.view(-1).detach().cpu().numpy()
        targets = np.asarray(y_true, dtype=np.float32).reshape(-1)[:len(preds)]

        if len(preds) != len(targets):
            raise ValueError(
                f"prediction/target misalignment: {len(preds)} predictions vs {len(targets)} targets"
            )

        return self._regression_metrics(preds, targets)

    def get_sequence_tensors(self, df, feature_cols, seq_len=20):
        print(f"[Debug] df rows: {len(df)} | num features: {len(feature_cols)} | seq_len: {seq_len}")
        effective_seq_len = min(seq_len, max(1, len(df) - 1))
        data = df[feature_cols].values.astype(np.float32)
        targets = df['spy_return_next1d'].values.astype(np.float32) if 'spy_return_next1d' in df.columns else np.zeros(len(df), dtype=np.float32)
        
        X, y = [], []
        for i in range(effective_seq_len, len(data)):
            X.append(data[i - effective_seq_len : i])
            y.append(targets[i])
            
        X_tensor = torch.tensor(np.array(X), dtype=torch.float32)
        y_tensor = torch.tensor(np.array(y), dtype=torch.float32)
        print(f"[Debug] Output tensor shape: {X_tensor.shape}")
        return X_tensor, y_tensor



    @staticmethod
    def _regression_metrics(preds, targets):
        preds = np.asarray(preds, dtype=np.float64).reshape(-1)
        targets = np.asarray(targets, dtype=np.float64).reshape(-1)
        mse = float(np.mean((preds - targets) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(preds - targets)))
        denom = (np.abs(targets) + np.abs(preds)) / 2.0
        smape = float(
            np.mean(np.where(denom < 1e-8, 0.0, np.abs(targets - preds) / (denom + 1e-8))) * 100
        )
        dir_acc = float(np.mean(np.sign(preds) == np.sign(targets)) * 100)
        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "smape": smape,
            "directional_accuracy": dir_acc,
        }

    def _train_and_score(self, label, model, X_train, y_train, X_test, y_test,
                         epochs=5, lr=1e-3):
        """Train the given module end to end and score it on the test windows."""
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            preds = model(X_train).view(-1)
            loss = criterion(preds, y_train[: len(preds)].reshape(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_preds = model(X_test).view(-1).numpy()
        targets = y_test[: len(test_preds)].numpy()

        result = {"model": label}
        result.update(self._regression_metrics(test_preds, targets))
        return result

    @staticmethod
    def _stack_streams(split_tensors):
        x_macro, x_market, x_sentiment, _ = split_tensors
        parts = [t for t in (x_macro, x_market, x_sentiment) if t is not None]
        return torch.cat(parts, dim=-1)

    def _evaluate_with_gating(self, label, backbone_factory, gating, epochs=5, lr=1e-3):
        if gating is None:
            return None

        X_train = self._stack_streams(gating["train"])
        X_test = self._stack_streams(gating["test"])
        y_train = gating["train"][3]
        y_test = gating["test"][3]

        macro_dim = int(gating["train"][0].shape[-1])
        market_dim = int(gating["train"][1].shape[-1])
        sentiment_dim = 0 if gating["train"][2] is None else int(gating["train"][2].shape[-1])

        model = GatedBaseline(
            backbone=backbone_factory(X_train.shape[-1]),
            macro_dim=macro_dim,
            market_dim=market_dim,
            sentiment_dim=sentiment_dim,
        )

        print(f"\n--- Evaluating {label}: DynamicFeatureGating + standalone backbone ---")
        print(
            f"[Debug] gated windows: train {tuple(X_train.shape)} / test {tuple(X_test.shape)} "
            f"(macro {macro_dim} | market {market_dim} | sentiment {sentiment_dim})"
        )
        return self._train_and_score(
            label, model, X_train, y_train, X_test, y_test, epochs=epochs, lr=lr
        )

    def evaluate_lstm(self, X_train, y_train, X_test, y_test, input_dim,
                      gating=None, epochs=5):
        print("\n--- Evaluating Baseline: LSTM ---")
        class BaselineLSTM(nn.Module):
            def __init__(self, input_dim, hidden_dim=64):
                super().__init__()
                self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
                self.fc = nn.Linear(hidden_dim, 1)
            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        # 1) Standalone baseline on the raw feature window.
        result = self._train_and_score(
            "LSTM", BaselineLSTM(input_dim), X_train, y_train, X_test, y_test, epochs=epochs
        )

        # 2) Same backbone behind the DynamicFeatureGating stage.
        gated = self._evaluate_with_gating(
            "LSTM + DFG", lambda fused_dim: BaselineLSTM(fused_dim), gating, epochs=epochs
        )
        if gated is not None:
            result["gated"] = gated
        return result

    def evaluate_gru(self, X_train, y_train, X_test, y_test, input_dim,
                     gating=None, epochs=5):
        print("\n--- Evaluating Baseline: GRU ---")
        class BaselineGRU(nn.Module):
            def __init__(self, input_dim, hidden_dim=64):
                super().__init__()
                self.lstm = nn.GRU(input_dim, hidden_dim, batch_first=True)
                self.fc = nn.Linear(hidden_dim, 1)
            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        result = self._train_and_score(
            "GRU", BaselineGRU(input_dim), X_train, y_train, X_test, y_test, epochs=epochs
        )

        gated = self._evaluate_with_gating(
            "GRU + DFG", lambda fused_dim: BaselineGRU(fused_dim), gating, epochs=epochs
        )
        if gated is not None:
            result["gated"] = gated
        return result

    def evaluate_vanilla_transformer(self, train_df, test_df, feature_cols, seq_len=20,
                                     pred_len=1, gating=None, epochs=3):
        print("\n--- Evaluating Baseline: Vanilla Transformer ---")
        from layers.Transformer_EncDec import Encoder, EncoderLayer, Decoder, DecoderLayer
        from layers.SelfAttention_Family import FullAttention, AttentionLayer
        from layers.Embed import DataEmbedding

        class Configs:
            def __init__(self, seq_len, pred_len, enc_in, dec_in, c_out):
                self.seq_len = seq_len
                self.pred_len = pred_len
                self.output_attention = False
                self.channel_independence = False
                self.enc_in = enc_in
                self.dec_in = dec_in
                self.c_out = c_out
                self.d_model = 64
                self.n_heads = 4
                self.e_layers = 2
                self.d_layers = 1
                self.d_ff = 128
                self.factor = 1
                self.dropout = 0.1
                self.activation = 'gelu'
                self.embed = 'timeF'
                self.freq = 'h'

        def create_windows(df, feature_cols, seq_len):
            data = df[feature_cols].values.astype(np.float32)
            targets = df['spy_return_next1d'].values.astype(np.float32) if 'spy_return_next1d' in df.columns else np.zeros(len(df))
            X, y = [], []
            for i in range(seq_len, len(data)):
                X.append(data[i - seq_len : i])
                y.append(targets[i])
            return torch.tensor(np.array(X)), torch.tensor(np.array(y))

        def build_vanilla(enc_in):
            """Build the vanilla (non-gated) backbone for a given input width."""
            configs = Configs(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in,
                              dec_in=enc_in, c_out=1)

            class VanillaTransformerModel(nn.Module):
                def __init__(self, configs):
                    super().__init__()
                    self.pred_len = configs.pred_len
                    self.output_attention = configs.output_attention
                    self.enc_in = configs.enc_in
                    self.dec_in = configs.dec_in
                    self.c_out = configs.c_out
                    self.enc_embedding = DataEmbedding(self.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)
                    self.encoder = Encoder(
                        [
                            EncoderLayer(
                                AttentionLayer(
                                    FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention),
                                    configs.d_model, configs.n_heads
                                ),
                                configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
                            ) for l in range(configs.e_layers)
                        ],
                        norm_layer=torch.nn.LayerNorm(configs.d_model)
                    )
                    self.dec_embedding = DataEmbedding(self.dec_in, configs.d_model, configs.embed, configs.freq, configs.dropout)
                    self.decoder = Decoder(
                        [
                            DecoderLayer(
                                AttentionLayer(FullAttention(True, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads),
                                AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads),
                                configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation,
                            ) for l in range(configs.d_layers)
                        ],
                        norm_layer=torch.nn.LayerNorm(configs.d_model),
                        projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
                    )

                def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
                    enc_out = self.enc_embedding(x_enc, x_mark_enc)
                    enc_out, attns = self.encoder(enc_out, attn_mask=None)
                    dec_out = self.dec_embedding(x_dec, x_mark_dec)
                    dec_out = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None)
                    return dec_out

                def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
                    if x_dec is None:
                        x_dec = torch.zeros_like(x_enc[:, -self.pred_len:,:])
                    dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, 0]

            return VanillaTransformerModel(configs)

        X_train, y_train = create_windows(train_df, feature_cols, seq_len)
        X_test, y_test = create_windows(test_df, feature_cols, seq_len)

        if len(X_test) == 0:
            print("Test set too small for the given sequence length.")
            return None

        # 1) Standalone baseline on the raw feature window.
        result = self._train_and_score(
            "Vanilla Transformer", build_vanilla(len(feature_cols)),
            X_train, y_train, X_test, y_test, epochs=epochs
        )

        # 2) Same backbone behind the DynamicFeatureGating stage.
        gated = self._evaluate_with_gating(
            "Vanilla Transformer + DFG", build_vanilla, gating, epochs=epochs
        )
        if gated is not None:
            result["gated"] = gated
        return result

    def evaluate_mamba_benchmark(self, train_df, test_df, feature_cols, seq_len=20, pred_len=1):
        print("\n--- Evaluating Baseline: Standalone Mamba ---")
        try:
            from mamba_ssm import Mamba
            from layers.Mamba_EncDec import Encoder, EncoderLayer
            from layers.Embed import DataEmbedding_inverted
        except ImportError:
            print("Mamba package not installed or path missing. Skipping Mamba baseline.")
            return None

        class Configs:
            def __init__(self, seq_len, pred_len, enc_in, d_model=64, d_state=16, d_ff=128, e_layers=2):
                self.seq_len = seq_len
                self.pred_len = pred_len
                self.output_attention = False
                self.use_norm = True
                self.d_model = d_model
                self.d_state = d_state
                self.embed = 'timeF'
                self.freq = 'h'
                self.dropout = 0.1
                self.class_strategy = 'projection'
                self.activation = 'gelu'
                self.d_ff = d_ff
                self.e_layers = e_layers
                self.enc_in = enc_in

        def create_windows(df, feature_cols, seq_len):
            data = df[feature_cols].values.astype(np.float32)
            targets = df['spy_return_next1d'].values.astype(np.float32) if 'spy_return_next1d' in df.columns else np.zeros(len(df))
            X, y = [], []
            for i in range(seq_len, len(data)):
                X.append(data[i - seq_len : i])
                y.append(targets[i])
            return torch.tensor(np.array(X)), torch.tensor(np.array(y))

        X_train, y_train = create_windows(train_df, feature_cols, seq_len)
        X_test, y_test = create_windows(test_df, feature_cols, seq_len)

        if len(X_test) == 0:
            print("Test set too small for the given sequence length.")
            return None

        configs = Configs(seq_len=seq_len, pred_len=1, enc_in=len(feature_cols))

        class MambaBenchmarkModel(nn.Module):
            def __init__(self, configs):
                super().__init__()
                self.seq_len = configs.seq_len
                self.pred_len = configs.pred_len
                self.use_norm = configs.use_norm
                self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
                self.encoder = Encoder(
                    [
                        EncoderLayer(
                            Mamba(d_model=configs.d_model, d_state=configs.d_state, d_conv=2, expand=1),
                            Mamba(d_model=configs.d_model, d_state=configs.d_state, d_conv=2, expand=1),
                            configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
                        ) for _ in range(configs.e_layers)
                    ],
                    norm_layer=torch.nn.LayerNorm(configs.d_model)
                )
                self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

            def forward(self, x_enc):
                if self.use_norm:
                    means = x_enc.mean(1, keepdim=True).detach()
                    x_enc = x_enc - means
                    stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
                    x_enc /= stdev
                _, _, N = x_enc.shape
                enc_out = self.enc_embedding(x_enc, None)
                enc_out, _ = self.encoder(enc_out, attn_mask=None)
                dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]
                if self.use_norm:
                    dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                    dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                return dec_out[:, -1, 0]

        model = MambaBenchmarkModel(configs)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        model.train()
        for epoch in range(3):
            optimizer.zero_grad()
            preds = model(X_train)
            loss = criterion(preds, y_train[:len(preds)])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_preds = model(X_test).view(-1).numpy()
            targets = y_test[:len(test_preds)].numpy()
            mse = np.mean((test_preds - targets) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(test_preds - targets))
            denom = (np.abs(targets) + np.abs(test_preds)) / 2.0
            smape = np.mean(np.where(denom < 1e-8, 0.0, np.abs(targets - test_preds) / (denom + 1e-8))) * 100
            dir_acc = np.mean((np.sign(test_preds) == np.sign(targets))) * 100
            
            return {
                "model": "Standalone Mamba", 
                "mse": mse, 
                "rmse": rmse, 
                "mae": mae, 
                "smape": smape, 
                "directional_accuracy": dir_acc
            }

    def evaluate_random_forest(self, train_df, test_df, feature_cols):
        print("\n--- Evaluating Baseline: Random Forest ---")
        from sklearn.ensemble import RandomForestRegressor
        X_train = train_df[feature_cols].values
        y_train = train_df['spy_return_next1d'].values
        X_test = test_df[feature_cols].values
        y_test = test_df['spy_return_next1d'].values

        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        test_preds = rf.predict(X_test)
        
        mse = np.mean((test_preds - y_test) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(test_preds - y_test))
        denom = (np.abs(y_test) + np.abs(test_preds)) / 2.0
        smape = np.mean(np.where(denom < 1e-8, 0.0, np.abs(y_test - test_preds) / (denom + 1e-8))) * 100
        dir_acc = np.mean((np.sign(test_preds) == np.sign(y_test))) * 100
        
        return {
            "model": "Random Forest", 
            "mse": mse, 
            "rmse": rmse, 
            "mae": mae, 
            "smape": smape, 
            "directional_accuracy": dir_acc
        }
    

    def compute_feature_target_r2(self, train_df, feature_cols, target_col='spy_return_next1d'):
        feature_r2_dict = {}
        y_true = train_df[target_col].values

        for col in feature_cols:
            x_col = train_df[col].values
            # Handle potential constant columns (zero variance)
            if np.std(x_col) < 1e-6:
                feature_r2_dict[col] = 0.0
                continue
                
        
            corr_matrix = np.corrcoef(x_col, y_true)
            if np.isnan(corr_matrix[0, 1]):
                feature_r2_dict[col] = 0.0
            else:
                r2_val = corr_matrix[0, 1] ** 2
                feature_r2_dict[col] = float(r2_val)

        # Sort features by highest R^2 descending
        sorted_features = sorted(feature_r2_dict.items(), key=lambda x: x[1], reverse=True)
        
        print("\n==================================================")
        print(" Top Features by Direct Global R^2 vs Target")
        print("==================================================")
        for rank, (feat, r2) in enumerate(sorted_features[:10], 1):
            print(f"{rank}. Feature: {feat:<30} | Global R^2: {r2:.6f}")

        return feature_r2_dict

    def compare_global_r2_with_lime(self, feature_r2_dict, lime_explanation):
        print("\n==================================================")
        print(" XAI Validation: Global R^2 vs. Local LIME Weights")
        print("==================================================")
        print("LIME terms are local sensitivity for ONE forecast window; R^2 is a global")
        print("linear association. Disagreement between the two is expected, not an error.")
        print(f"{'Feature Name':<30} | {'Global R^2':<15} | {'LIME Weight':<15}")
        print("-" * 68)

        # LIME labels are bare feature names here, but they can still carry an interval
        # condition ("spy_close <= 0.12") or a tNN_ time-step prefix. Splitting on '_' and
        # keeping the last token turned "spy_close" into "close", so every lookup missed and
        # the whole column printed 0.0000.
        def _raw_feature_name(label):
            name = str(label)
            for sep in (" <= ", " < ", " >= ", " > ", " = "):
                if sep in name:
                    name = name.split(sep)[0]
                    break
            return re.sub(r"^t\d+_", "", name)

        # Compare the features LIME actually ranked. Looking up the first five dataframe
        # columns instead meant every row missed the (five-feature) LIME explanation and
        # printed a fake 0.0000 next to a real global R^2.
        lime_items = sorted(lime_explanation.as_list(), key=lambda kv: abs(kv[1]), reverse=True)

        for feat, lime_wt in lime_items:
            name = _raw_feature_name(feat)
            r2 = feature_r2_dict.get(name)
            r2_str = f"{r2:.6f}" if r2 is not None else "n/a"
            print(f"{name:<30} | {r2_str:<15} | {lime_wt:<15.4f}")

    # ------------------------------------------------------------------
    # XAI faithfulness audit: LIME ranking vs. random / bottom-K ablation
    # ------------------------------------------------------------------
    @staticmethod
    def _raw_feature_name(label):
        """Strip a discretiser interval condition ("x <= 0.12") and any tNN_ step prefix."""
        name = str(label)
        for sep in (" <= ", " < ", " >= ", " > ", " = "):
            if sep in name:
                name = name.split(sep)[0]
                break
        return re.sub(r"^t\d+_", "", name).strip()

    def _lime_ranking_over_windows(self, xai_layer, fusion_layer, ssm_layer,
                                   x_macro, x_market, x_sentiment, feature_names,
                                   n_windows=20, seed=42):
        """Mean per-step LIME |weight| per channel, over sampled real test windows.

        Two scope fixes make this comparable with the ablation:
        * attributions come from actual test windows (the population the RMSE is
          measured on), not the synthetic recursive forecast window;
        * each explanation covers the whole flattened window, and the per-timestep
          weights are averaged into one term per channel - the same whole-window
          scope the permutation ablation uses. The old ranking scored only the last
          row, so it could not agree with a whole-window knockout by construction.
        """
        n = int(x_macro.shape[0])
        if n == 0:
            return []
        rng = np.random.default_rng(seed)
        idxs = rng.choice(n, size=min(int(n_windows), n), replace=False)
        collected = {name: [] for name in feature_names}
        for i in idxs:
            win = torch.cat(
                [x_macro[i], x_market[i], x_sentiment[i]], dim=-1
            ).detach().cpu().numpy()
            win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
            try:
                exp = xai_layer.explain_prediction(
                    fusion_layer, ssm_layer, win[-1].copy(), win,
                    num_features=len(feature_names), num_samples=1500,
                )
            except Exception as exc:
                print(f"[Warning] LIME ranking failed on test window {int(i)}: {exc}")
                continue
            # `as_ranking()` is the whole-window ranking (mean |weight| over the 20
            # steps); fall back to whatever as_list() offers on an older explainer.
            if hasattr(exp, "as_ranking"):
                pairs = exp.as_ranking()
            else:
                pairs = exp.as_list()
            for label, weight in pairs:
                name = self._raw_feature_name(label)
                if name in collected:
                    collected[name].append(abs(float(weight)))
        ranked = [(name, float(np.mean(v)) if v else 0.0) for name, v in collected.items()]
        ranked.sort(key=lambda kv: kv[1], reverse=True)
        return ranked

    def run_feature_degradation_test(
            self,
            fusion_layer,
            ssm_layer,
            proj_market,
            proj_context,
            x_macro,
            x_market,
            x_sentiment,
            y_true,
            feature_names,
            top_features,
            macro_dim,
            market_dim,
            xai_layer=None,
            k=None,
            n_random_seeds=25,
            n_lime_windows=20,
            seed=42,
    ):
        """Ablation audit: does knocking out LIME's top features hurt more than knocking out
        random features?

        The previous version reported a single number (top-5 zeroed in standardised space vs.
        baseline) with nothing to compare it against, so a negative delta was uninterpretable.
        Three things are fixed here:

        1. Ablation semantics. Writing 0.0 into a standardised column substitutes the training
           mean (a neutral value), it does not remove the input. The headline ablation is now a
           permutation of the column across test windows: the marginal distribution is kept but
           its relation to the target is destroyed, which is what "this input carries no usable
           signal" actually means. Mean substitution is still reported, side by side.
        2. A baseline to compare against. Random-K knockouts are averaged over several seeds,
           and LIME's bottom-K is ablated too, so the top-K result is read as a percentile of a
           distribution instead of in isolation.
        3. Ablation scope. LIME now explains the whole flattened window, so the ranking and
           the knockout share one scope. The last-step knockout is kept as a scope check:
           it shows how much of the ranking's effect lives in the newest row alone.

        A negative delta is not by itself an XAI failure: LIME can be perfectly faithful about
        what the model USES while those inputs are still uninformative out of sample. What tests
        the ranking is whether it degrades more than random.
        """
        print("\n==================================================")
        print(" Feature Ablation Audit (XAI faithfulness test)")
        print("==================================================")

        fusion_layer.eval()
        ssm_layer.eval()
        proj_market.eval()
        proj_context.eval()

        def predict(macro, market, sent):
            with torch.no_grad():
                h_t = proj_market(market)
                h_c = proj_context(torch.cat([macro, sent], dim=-1))
                fused, gate = fusion_layer(macro, market, sent, h_t, h_c)
                p_hat, _ = ssm_layer(
                    fused, gate, delta_input=torch.cat([macro, market], dim=-1)
                )
            return p_hat.view(-1).detach().cpu().numpy()

        baseline_preds = predict(x_macro, x_market, x_sentiment)
        y_true_arr = np.asarray(y_true, dtype=np.float32).reshape(-1)[:len(baseline_preds)]

        def score(preds):
            mse = float(np.mean((preds - y_true_arr) ** 2))
            return {
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "mae": float(np.mean(np.abs(preds - y_true_arr))),
                "directional_accuracy": float(
                    np.mean(np.sign(preds) == np.sign(y_true_arr)) * 100.0
                ),
            }

        base = score(baseline_preds)

        macro_dim = int(macro_dim)
        market_dim = int(market_dim)

        def stream_index(name):
            if name not in feature_names:
                return None
            idx = feature_names.index(name)
            if idx < macro_dim:
                return "macro", idx
            if idx < macro_dim + market_dim:
                return "market", idx - macro_dim
            return "sent", idx - macro_dim - market_dim

        def ablate(names, how="permute", scope="window", rng=None):
            streams = {
                "macro": x_macro.clone(),
                "market": x_market.clone(),
                "sent": x_sentiment.clone(),
            }
            n = streams["macro"].shape[0]
            used = []
            for name in names:
                loc = stream_index(name)
                if loc is None:
                    continue
                stream, col = loc
                target = streams[stream]
                if how == "zero":
                    if scope == "window":
                        target[:, :, col] = 0.0
                    else:
                        target[:, -1, col] = 0.0
                else:
                    perm = torch.as_tensor(
                        rng.permutation(n), dtype=torch.long, device=target.device
                    )
                    if scope == "window":
                        target[:, :, col] = target[perm, :, col]
                    else:
                        target[:, -1, col] = target[perm, -1, col]
                used.append(name)
            return predict(streams["macro"], streams["market"], streams["sent"]), used

        # --- feature ranking -------------------------------------------------
        lime_rank = []
        ranking_source = "monthly forecast window (single LIME explanation)"
        if xai_layer is not None:
            lime_rank = self._lime_ranking_over_windows(
                xai_layer, fusion_layer, ssm_layer, x_macro, x_market, x_sentiment,
                feature_names, n_windows=n_lime_windows, seed=seed,
            )
            if lime_rank:
                ranking_source = (
                    f"LIME mean |weight| over {min(int(n_lime_windows), int(x_macro.shape[0]))} "
                    "sampled test windows"
                )
        if not lime_rank:
            lime_rank = [
                (
                    self._raw_feature_name(item["feature"] if isinstance(item, dict) else item),
                    abs(float(item["weight"])) if isinstance(item, dict) else 1.0,
                )
                for item in top_features
            ]
            lime_rank.sort(key=lambda kv: kv[1], reverse=True)

        lime_rank = [(name, weight) for name, weight in lime_rank if name in feature_names]
        if not lime_rank:
            print("[Warning] No LIME features matched the model's feature names; aborting audit.")
            return {
                "baseline_rmse": base["rmse"],
                "degraded_rmse": base["rmse"],
                "rmse_increase_pct": 0.0,
            }

        k = int(k) if k else max(len(top_features), 5)
        k = max(1, min(k, len(lime_rank)))
        lime_top = [name for name, _ in lime_rank[:k]]
        lime_bottom = [name for name, _ in lime_rank[-k:]]

        print(f"Ranking source : {ranking_source}")
        print(f"LIME top-{k:<2}    : {lime_top}")
        print(f"LIME bottom-{k:<2} : {lime_bottom}")
        print(f"Ablation       : permutation across the {len(y_true_arr)} test windows "
              "(distribution kept, signal to target destroyed)")

        # --- ablations -------------------------------------------------------
        rng = np.random.default_rng(seed)

        top_perm_preds, top_used = ablate(lime_top, "permute", "window", rng)
        top_perm = score(top_perm_preds)

        top_latest_preds, _ = ablate(lime_top, "permute", "latest", rng)
        top_latest = score(top_latest_preds)

        bottom_preds, _ = ablate(lime_bottom, "permute", "window", rng)
        bottom_perm = score(bottom_preds)

        top_zero_preds, _ = ablate(lime_top, "zero", "window", rng)
        top_zero = score(top_zero_preds)

        all_names = [name for name, _ in lime_rank]
        rand_perm, rand_zero, rand_sets, rand_perm_dir = [], [], [], []
        for s in range(int(n_random_seeds)):
            r = np.random.default_rng(seed + 1000 + s)
            pick = [str(x) for x in r.choice(all_names, size=min(k, len(all_names)), replace=False)]
            p_preds, _ = ablate(pick, "permute", "window", r)
            p_stats = score(p_preds)
            rand_perm.append(p_stats["rmse"])
            rand_perm_dir.append(p_stats["directional_accuracy"])
            z_preds, _ = ablate(pick, "zero", "window", r)
            rand_zero.append(score(z_preds)["rmse"])
            rand_sets.append(pick)

        rand_perm = np.asarray(rand_perm, dtype=np.float64)
        rand_perm_dir = np.asarray(rand_perm_dir, dtype=np.float64)
        rand_zero = np.asarray(rand_zero, dtype=np.float64)
        rand_perm_delta = (rand_perm - base["rmse"]) / base["rmse"] * 100.0
        rand_zero_delta = (rand_zero - base["rmse"]) / base["rmse"] * 100.0

        def delta(stats):
            return (stats["rmse"] - base["rmse"]) / base["rmse"] * 100.0 if base["rmse"] else 0.0

        top_delta = delta(top_perm)
        latest_delta = delta(top_latest)
        bottom_delta = delta(bottom_perm)
        zero_delta = delta(top_zero)

        print(f"Knocked out {len(top_used)}/{len(lime_top)} named features "
              f"(missing from model inputs: {[n for n in lime_top if n not in top_used]})")

        print("\n--- Ablation Results (RMSE) ---")
        print(f"{'Baseline':<26} : {base['rmse']:.4f}")
        print(f"LIME top-{k} permuted        : {top_perm['rmse']:.4f}  ({top_delta:+.2f}%)")
        print(f"Random-{k} permuted mean     : {rand_perm.mean():.4f}  "
              f"({rand_perm_delta.mean():+.2f}% +/- {rand_perm_delta.std():.2f}%)")
        print(f"Random-{k} permuted range    : {rand_perm.min():.4f} .. {rand_perm.max():.4f}")
        print(f"LIME bottom-{k} permuted     : {bottom_perm['rmse']:.4f}  ({bottom_delta:+.2f}%)")
        print(f"LIME top-{k} latest row only : {top_latest['rmse']:.4f}  ({latest_delta:+.2f}%)"
              "  <- scope check, not the LIME scope")

        print("\n--- Mean-Substitution Ablation (standardised 0.0 = training mean) ---")
        print(f"LIME top-{k}                  : {top_zero['rmse']:.4f}  ({zero_delta:+.2f}%)")
        print(f"Random-{k} mean               : {rand_zero.mean():.4f}  "
              f"({rand_zero_delta.mean():+.2f}% +/- {rand_zero_delta.std():.2f}%)")

        print("\n--- Full Metric Table ---")
        print(f"{'Metric':<8} | {'Baseline':<10} | {'LIME top':<10} | {'Random (mean+/-sd)':<22} | {'LIME bottom':<11}")
        print("-" * 74)
        for key, fmt, label in (
            ("rmse", "{:.4f}", "RMSE"),
            ("mae", "{:.4f}", "MAE"),
            ("mse", "{:.6f}", "MSE"),
            ("directional_accuracy", "{:.2f}", "DIRACC"),
        ):
            if key == "rmse":
                rnd_txt = f"{rand_perm.mean():.4f} +/- {rand_perm.std():.4f}"
            elif key == "directional_accuracy":
                rnd_txt = f"{rand_perm_dir.mean():.2f} +/- {rand_perm_dir.std():.2f}"
            else:
                rnd_txt = "n/a"
            print(f"{label:<8} | {fmt.format(base[key]):<10} | "
                  f"{fmt.format(top_perm[key]):<10} | {rnd_txt:<22} | {fmt.format(bottom_perm[key]):<11}")
        print("-" * 74)
        print("RMSE / MAE / MSE: error under the knockout (lower is better). "
              "DIRACC: directional accuracy in % (higher is better).")

        # --- verdict ---------------------------------------------------------
        spread = rand_perm_delta.std()
        z_score = (top_delta - rand_perm_delta.mean()) / spread if spread > 1e-12 else 0.0
        percentile = float((rand_perm_delta < top_delta).mean() * 100.0)
        # Signed delta answers "does the model get worse"; |delta| answers "does the
        # knockout move the model at all", which is the faithfulness question when the
        # features happen to be harmful out of sample (a large move in either direction
        # still means LIME found inputs the network leans on).
        influence_percentile = float((np.abs(rand_perm_delta) < abs(top_delta)).mean() * 100.0)
        random_abs_mean = float(np.abs(rand_perm_delta).mean())

        print("\n--- Faithfulness Verdict ---")
        print(f"Influence of LIME top-{k} (|delta|)     : {abs(top_delta):.2f}% -> "
              f"{influence_percentile:.0f}th percentile of random-{k} |delta| "
              f"(mean {random_abs_mean:.2f}%)")
        print(f"LIME top-{k} delta sits at the {percentile:.0f}th percentile of the random-{k} "
              f"distribution (z = {z_score:+.2f}).")
        if top_delta <= 0:
            verdict_code = "not-supported"
            if influence_percentile >= 90:
                verdict = (
                    "Knocking out LIME's top features does not raise test error, but it moves error "
                    f"more than {influence_percentile:.0f}% of random-{k} knockouts: the ranking does "
                    "track inputs the network leans on, and on this test regime that reliance is "
                    "harmful (they carry noise/overfit). Faithfulness to the model and predictive "
                    "usefulness are separate claims - this isolates the first from the second."
                )
            else:
                verdict = (
                    "Knocking out LIME's top features neither raises test error nor moves it more "
                    f"than random-{k} knockouts, so the ranking is not identifying the inputs that "
                    "drive this model's error."
                )
        elif percentile >= 90:
            verdict_code = "faithful"
            verdict = (
                "LIME's top features hurt more than almost every random-K knockout, which is the "
                "expected signature of a faithful ranking."
            )
        elif percentile >= 50:
            verdict_code = "weak"
            verdict = (
                "LIME's top features hurt more than the median random-K knockout but stay inside "
                "normal random variation: suggestive, not significant."
            )
        else:
            verdict_code = "not-supported"
            verdict = (
                "LIME's top features hurt no more than a typical random-K knockout, so LIME is not "
                "pointing at the inputs that actually drive test error."
            )
        print(verdict)

        return {
            "baseline_rmse": base["rmse"],
            "degraded_rmse": top_perm["rmse"],
            "rmse_increase_pct": top_delta,
            "baseline_mae": base["mae"],
            "degraded_mae": top_perm["mae"],
            "mae_increase_pct": (top_perm["mae"] - base["mae"]) / base["mae"] * 100.0 if base["mae"] else 0.0,
            "baseline_mse": base["mse"],
            "degraded_mse": top_perm["mse"],
            "baseline_dir_acc": base["directional_accuracy"],
            "degraded_dir_acc": top_perm["directional_accuracy"],
            "dir_acc_change_pts": top_perm["directional_accuracy"] - base["directional_accuracy"],
            "random_dir_acc_mean": float(rand_perm_dir.mean()),
            "random_dir_acc_std": float(rand_perm_dir.std()),
            "random_rmse_pct_mean": float(rand_perm_delta.mean()),
            "random_rmse_pct_std": float(spread),
            "random_rmse_pct_min": float(rand_perm_delta.min()),
            "random_rmse_pct_max": float(rand_perm_delta.max()),
            "percentile_vs_random": percentile,
            "influence_percentile_vs_random": influence_percentile,
            "random_abs_delta_mean_pct": random_abs_mean,
            "z_score_vs_random": float(z_score),
            "bottom_k_rmse_pct": bottom_delta,
            "last_step_rmse_pct": latest_delta,
            "mean_substitution_rmse_pct": zero_delta,
            "random_mean_substitution_rmse_pct_mean": float(rand_zero_delta.mean()),
            "random_mean_substitution_rmse_pct_std": float(rand_zero_delta.std()),
            "k": int(k),
            "lime_features": lime_top,
            "ranking_source": ranking_source,
            "verdict": verdict_code,
        }
