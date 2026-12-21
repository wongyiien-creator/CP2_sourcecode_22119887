from LLMExtraction import *
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DummyExtractionResult:
        def __init__(self):
            self.Escore = [0.2, 0.5, 0.3]             # [fear, greed, panic]
            self.Bscore = [0.6, 0.1, 0.3]             # [buying, selling, holding]
            self.Nmatrix = [[0.8, 0.2], [0.1, 0.9]]   # 2x2 market state matrix

class Zpool:
    sentiment: pd.DataFrame
    market_price: pd.DataFrame
    macro: pd.DataFrame

class DynamicFeatureGatingFusion(nn.Module):    
    def __init__(self, feature_dim: int, hidden_dim: int = 32, dropout: float = 0.2,
                 semantic_dim: int = 0, sem_bottleneck: int = 3,
                 sem_init_scale: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.semantic_dim = int(semantic_dim)
        self.mlp1 = nn.Linear(feature_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.mlp2 = nn.Linear(hidden_dim, feature_dim)
        self.sigmoid = nn.Sigmoid()

        self.sem_bottleneck = int(sem_bottleneck)
        if self.semantic_dim > 0:
            self.sem_proj = nn.Linear(self.semantic_dim, self.sem_bottleneck)
            self.sem_unproj = nn.Linear(self.sem_bottleneck, self.semantic_dim)
            self.sem_dropout = nn.Dropout(dropout)
            self.sem_scale = nn.Parameter(torch.tensor(float(sem_init_scale)))
        else:
            self.sem_proj = None
            self.sem_unproj = None
            self.sem_dropout = None
            self.sem_scale = None

    def semantic_l2(self):
        if self.sem_proj is None:
            return None
        return self.sem_proj.weight.pow(2).sum() + self.sem_unproj.weight.pow(2).sum()

    def transform_semantic(self, x_sentiment: torch.Tensor) -> torch.Tensor:
        if self.sem_proj is None:
            return x_sentiment
        s = torch.tanh(self.sem_proj(x_sentiment))
        s = self.sem_dropout(s)
        s = self.sem_unproj(s)
        return s * self.sem_scale

    def forward(self, 
                x_macro: torch.Tensor, 
                x_market: torch.Tensor, 
                x_sentiment: torch.Tensor=None, 
                h_t: torch.Tensor=None, 
                h_c: torch.Tensor=None) -> tuple[torch.Tensor, torch.Tensor]:
      
        # 1. Concatenate input feature spaces to form Z = [X_macro, X_market, X_sentiment]
        parts = [x_macro, x_market]
        if self.semantic_dim > 0:
            # A missing or empty sentiment tensor is zero-filled, so Z keeps its width.
            if x_sentiment is None or x_sentiment.shape[-1] == 0:
                x_sentiment = torch.zeros(
                    x_macro.shape[0], x_macro.shape[1], self.semantic_dim,
                    dtype=x_macro.dtype, device=x_macro.device,
                )
            parts.append(self.transform_semantic(x_sentiment))
        Z = torch.cat(parts, dim=-1)  # [Batch, Seq_Len, Feature_Dim]

        g_logits = self.mlp1(Z)
        g_logits = self.gelu(g_logits)
        g_logits = self.dropout(g_logits)
        g_logits = self.mlp2(g_logits)
        g_weights = self.sigmoid(g_logits)  # [Batch, Seq_Len, Feature_Dim]

        O = (g_weights * h_t) + ((1.0 - g_weights) * h_c) + Z

        return O, g_weights

def prepare_fusion_inputs(df, extracted_features=None, batch_idx=None, seq_len=20):    
    escore = extracted_features.Escore
    bscore = extracted_features.Bscore
    nmatrix = [val for row in extracted_features.Nmatrix for val in row]
    sentiment_vector = escore + bscore + nmatrix
    
    macro_cols = ["gs10","gs2","gs3m","gs1","gs5","gs30","t10y2y","t10y3m","t10y2y_inverted",
                "t10y3m_inverted", "unemployment_rate", "initial_claims", "unemp_3m_avg", "sahm_rule_indicator", 
                "sahm_triggered","claims_yoy_pct", "cpi_all_items", "core_cpi", "core_pce", "cpi_yoy_pct",         
                "core_cpi_yoy_pct", "core_pce_yoy_pct"]

    market_cols = ["spy_open", "spy_high", "spy_low", "spy_close", "spy_volume",
                "spy_return_1d", "spy_gap_pct", "spy_range_pct", "spy_return_5d", "spy_return_20d",
                "vix_close", "vix_pct_chg","spy_dist_sma50", "spy_dist_sma200", "spy_rsi_14", "spy_vol_ratio_20d","spy_close_log", "spy_open_log", "spy_volume_log"]

    macro_cols = [c for c in macro_cols if c in df.columns]
    market_cols = [c for c in market_cols if c in df.columns]
    
    # Ensure batch_idx defaults safely to the end of the dataframe if not specified
    if batch_idx is None or batch_idx > len(df):
        batch_idx = len(df)
    batch_idx = max(1, batch_idx)
    
    # Grab historical window safely
    start_idx = max(0, batch_idx - seq_len)
    window_df = df.iloc[start_idx : batch_idx]
    
    # Bulletproof padding if window is empty or shorter than seq_len
    if len(window_df) == 0:
        window_df = pd.concat([df.iloc[[0]]] * seq_len, ignore_index=True)
    elif len(window_df) < seq_len:
        pad_rows = seq_len - len(window_df)
        padding = pd.concat([window_df.iloc[[0]]] * pad_rows, ignore_index=True)
        window_df = pd.concat([padding, window_df], ignore_index=True)

    x_macro_np = window_df[macro_cols].values.astype(np.float32)
    x_market_np = window_df[market_cols].values.astype(np.float32)
    
    # Broadcast sentiment vector across all time steps in the window
    x_sentiment_np = np.tile(np.array(sentiment_vector, dtype=np.float32), (seq_len, 1))
    
    # Convert to Tensors with strict [1, Seq_Len, Features] shapes
    x_macro = torch.tensor(x_macro_np, dtype=torch.float32).unsqueeze(0)
    x_market = torch.tensor(x_market_np, dtype=torch.float32).unsqueeze(0)
    x_sentiment = torch.tensor(x_sentiment_np, dtype=torch.float32).unsqueeze(0)
    
    return x_macro, x_market, x_sentiment

