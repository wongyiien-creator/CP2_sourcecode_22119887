from datetime import datetime
import time
import torch
import torch.optim as optim
import torch.nn as nn
from DataRetrieval import *
from sklearn.preprocessing import StandardScaler
from DataPrepocess import *
from NewsFilter import *
from DynamicFeatureGating import *
from CoreMachineLearning import *
from XAIProcessing import *
from sklearn.metrics import accuracy_score
from LLMExtraction import *
from FirebaseManager import *
from Testing import *
import os
import numpy as np
import pandas as pd
import json
from concurrent.futures import ProcessPoolExecutor
from seed_sweep import (
    build_layers,
    evaluate_core_only,
    evaluate_fixed_gate,
    gating_diagnostics,
    sweep_task,
    train_core_only,
    train_fusion_fixed_gate,
    train_layers,
    init_worker as _sweep_init,
)

class MainController:
    def __init__(self):
        # Exposed for downstream consumers (e.g. the web dashboard) so the extracted sentiment vectors are reachable without changing run().
        self.monthly_results = None
        self.result_vectors = None

    @staticmethod
    def _raw_last_close(last_index):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csv", "market_prices.csv")
        try:
            raw = pd.read_csv(path)
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            raw = raw.dropna(subset=["date"]).set_index("date").sort_index()
            close = pd.to_numeric(raw["spy_close"], errors="coerce")
            close = close[~close.index.duplicated(keep="last")]
            close = close.reindex(close.index.union(pd.DatetimeIndex([last_index]))).ffill()
            return float(close.loc[last_index])
        except Exception as e:
            print(f"[Warning] Could not read the raw SPY close ({e}); falling back to cached close.")
            return None

    @staticmethod
    def _fit_affine(x, y, min_rows: int = 50):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < min_rows or float(np.std(x[ok])) < 1e-12:
            return None
        a, b = np.polyfit(x[ok], y[ok], 1)
        resid = y[ok] - (a * x[ok] + b)
        ss_tot = float(np.sum((y[ok] - y[ok].mean()) ** 2))
        r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
        return float(a), float(b), float(r2)

    def _fit_price_bridge(self, market_arr, raw_returns_pct, market_cols, fit_end: int):
        fit_end = int(fit_end)
        out = {"levels": {}, "ohlc": {}, "spread": {}, "returns": {}, "log_returns": {},
               "notes": {}}
        if fit_end < 60:
            return out

        pct = np.asarray(raw_returns_pct, dtype=np.float64)
        col = {c: market_arr[:, market_cols.index(c)].astype(np.float64) for c in market_cols}

        # The return realised ON row t is raw_returns_pct[t-1] (the target stored on row t-1 is the t-1 -> t move), so a level change from t-1 to t pairs with that same return.
        realized = pct[:-1][: fit_end - 1] / 100.0
        n = len(realized)

        # 1) The close is the anchor: a realised return rho moves it by a constant number of scaled units (k = alpha * P), which is exactly what the fitted slope measures.
        close_full = col.get("spy_close")
        k_close = None
        if close_full is not None and n >= 50:
            d_close = np.diff(close_full)[:n]
            fit = self._fit_affine(realized, d_close)
            if fit and fit[2] > 0.05:
                k_close = fit[0]
                out["levels"]["spy_close"] = {"k": k_close, "r2": fit[2]}
                out["notes"]["spy_close"] = f"k={k_close:.3f}/unit return (R2={fit[2]:.2f})"
            elif float(np.std(realized)) > 1e-9 and float(np.std(d_close)) > 1e-9:
                # Noisy anchor: advance the level (variance-matched) instead of freezing it.
                k_close = float(np.std(d_close) / np.std(realized))
                out["levels"]["spy_close"] = {"k": k_close, "r2": 0.0}
                out["notes"]["spy_close"] = f"k={k_close:.3f} (variance fallback)"

        if close_full is not None:
            # 2) Open/high/low are the same raw dollars under their own scaling, so link them to the close LEVEL. A per-column return slope is too noisy and breaks the intraday shape (it moved `open` ~3x less than `close`); the level link keeps it intact.
            for name in ("spy_open", "spy_high", "spy_low"):
                if name not in col:
                    continue
                fit = self._fit_affine(close_full[:fit_end], col[name][:fit_end])
                if fit and fit[2] > 0.9:
                    out["ohlc"][name] = {"slope": fit[0], "r2": fit[2]}
                    out["notes"][name] = f"link={fit[0]:.3f}x close (R2={fit[2]:.3f})"

            # 3) Distance-to-SMA channels ride the price level too; their fitted beta is damped by mean reversion, which is the right response for a one-month step.
            for name in ("spy_dist_sma50", "spy_dist_sma200"):
                if name not in col:
                    continue
                fit = self._fit_affine(close_full[:fit_end], col[name][:fit_end])
                if fit and fit[2] > 0.02:
                    out["spread"][name] = {"slope": fit[0], "r2": fit[2]}
                    out["notes"][name] = f"beta={fit[0]:.3f}x close (R2={fit[2]:.2f})"

        # 4) Return channels: the scaled value is an affine function of the raw return, so they are written from the projected return rather than accumulated.
        if "spy_return_1d" in col:
            fit = self._fit_affine(realized * 100.0, col["spy_return_1d"][1:fit_end])
            if fit:
                out["returns"]["spy_return_1d"] = {"a": fit[0], "b": fit[1], "r2": fit[2]}
                out["notes"]["spy_return_1d"] = f"a={fit[0]:.3f} b={fit[1]:.3f} (R2={fit[2]:.2f})"

        if "spy_close_log" in col:
            fit = self._fit_affine(np.log1p(realized) * 100.0, col["spy_close_log"][1:fit_end])
            if fit:
                out["log_returns"]["spy_close_log"] = {"a": fit[0], "b": fit[1], "r2": fit[2]}
                out["notes"]["spy_close_log"] = f"a={fit[0]:.3f} b={fit[1]:.3f} (R2={fit[2]:.2f})"

        gross = pd.Series(1.0 + pct / 100.0)
        for name, window in (("spy_return_5d", 5), ("spy_return_20d", 20)):
            if name not in col:
                continue
            trailing = (gross.rolling(window).apply(np.prod, raw=True).shift(1) - 1.0) * 100.0
            fit = self._fit_affine(trailing.values[:fit_end], col[name][:fit_end])
            if fit:
                out["returns"][name] = {"a": fit[0], "b": fit[1], "r2": fit[2]}
                out["notes"][name] = f"a={fit[0]:.3f} b={fit[1]:.3f} (R2={fit[2]:.2f})"

        return out

    @staticmethod
    def _calibrate_daily_bias(fusion_layer, ssm_layer, proj_market, proj_context,
                              x_macro_val, x_market_val, x_sentiment_val, y_val_tensor):
        layers = (fusion_layer, ssm_layer, proj_market, proj_context)
        was_training = [layer.training for layer in layers]
        for layer in layers:
            layer.eval()
        try:
            with torch.no_grad():
                h_t = proj_market(x_market_val)
                h_c = proj_context(torch.cat([x_macro_val, x_sentiment_val], dim=-1))
                O, g_weights = fusion_layer(x_macro_val, x_market_val, x_sentiment_val, h_t, h_c)
                p_hat, _ = ssm_layer(
                    O, g_weights, delta_input=torch.cat([x_macro_val, x_market_val], dim=-1)
                )
        finally:
            for layer, training in zip(layers, was_training):
                layer.train(training)

        pred = p_hat.detach().cpu().numpy().reshape(len(x_macro_val), -1)[:, -1]
        actual = y_val_tensor.detach().cpu().numpy().reshape(-1)
        n = int(min(len(pred), len(actual)))
        if n == 0:
            return 0.0, {"n": 0, "mean_pred": 0.0, "mean_actual": 0.0}
        mean_pred = float(np.mean(pred[:n]))
        mean_actual = float(np.mean(actual[:n]))
        return mean_pred - mean_actual, {
            "n": n, "mean_pred": mean_pred, "mean_actual": mean_actual,
        }

    def _advance_price_block(self, last_row, bridge, market_cols, predicted_daily_return,
                             trading_days: int = 21):
        row = np.asarray(last_row, dtype=np.float64).reshape(-1)
        out = row.copy()
        idx = {c: i for i, c in enumerate(market_cols)}
        daily = float(predicted_daily_return) / 100.0
        monthly = (1.0 + daily) ** trading_days - 1.0
        moved = []

        d_close = 0.0
        spec = bridge.get("levels", {}).get("spy_close")
        if spec is not None and "spy_close" in idx:
            d_close = spec["k"] * monthly
            out[idx["spy_close"]] = row[idx["spy_close"]] + d_close
            moved.append("spy_close")

        for name, spec in bridge.get("ohlc", {}).items():
            out[idx[name]] = row[idx[name]] + spec["slope"] * d_close
            moved.append(name)

        for name, spec in bridge.get("spread", {}).items():
            out[idx[name]] = row[idx[name]] + spec["slope"] * d_close
            moved.append(name)

        spec = bridge.get("returns", {}).get("spy_return_1d")
        if spec is not None:
            out[idx["spy_return_1d"]] = spec["a"] * float(predicted_daily_return) + spec["b"]

        spec = bridge.get("log_returns", {}).get("spy_close_log")
        if spec is not None:
            out[idx["spy_close_log"]] = spec["a"] * (np.log1p(daily) * 100.0) + spec["b"]

        for name, window in (("spy_return_5d", 5), ("spy_return_20d", 20)):
            spec = bridge.get("returns", {}).get(name)
            if spec is not None:
                out[idx[name]] = spec["a"] * ((1.0 + daily) ** window - 1.0) * 100.0 + spec["b"]

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), monthly, moved

    def run(self, log_path: str = "pipeline_output.txt"):
        log_file = open(log_path, "w", encoding="utf-8")
        
        def log(msg: str, echo: bool = False):
            line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
            log_file.write(line + "\n")
            log_file.flush()
            if echo:
                print(line, flush=True)
    
        log(f"Pipeline run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.")

        try:
            print("Running Data Retrieval and Preprocessing for textual features")
            retrieval = DataRetrieval()
            processing = DataPreprocess()
            firebase = FirebaseManager()
            cache_path = 'kfn_cache.parquet'

            if not os.path.exists(cache_path):
                kfn = retrieval.import_data('kfn')
                kfn = kfn.df.copy()
                nsr = retrieval.import_data('nsr').copy()
                print("retrieval complete")
                kfn = processing.nlp_processing(kfn, 'title')
                nsr = processing.nlp_processing(nsr, 'title')
                kfn.to_parquet(cache_path)
                print("Processed KFN cached locally.")
            else:
                kfn = pd.read_parquet(cache_path)
                nsr = retrieval.import_data('nsr').copy()
                nsr = processing.nlp_processing(nsr, 'title')
                print("Loaded KFN from local cache.")
        

            # Join title for TF-IDF on the processed kfn dataframe
            kfn['title_text'] = kfn['title'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))
            nsr['title_text'] = nsr['title'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

            
            approved_cache_path = "approved_news.json"

            if os.path.exists(approved_cache_path):
                with open(approved_cache_path, "r", encoding="utf-8") as f:
                    df_approved = json.load(f)
                print(f"[NewsFilter] Loaded {len(df_approved)} approved articles from {approved_cache_path}.")
            else:
                print("Running News Filter")
                news_filter = News_Filter(kfn)
                X = news_filter.tfidf_representation('title_text')
                print('TF-IDF shape:', X.shape)
                y = kfn['label'].values
                news_filter.split_data(X, y)
                print('Training ExtraTrees...')
                news_filter.extra_tree()
                print('ExtraTrees done')
                print('Training SVC...')
                news_filter.support_vector_classifier()
                print('SVC done')
                print('Training RandomForest...')
                news_filter.random_forest()
                print('RandomForest done')
                print('Evaluating ensemble...')
                final_preds = news_filter.predict_weighted_ensemble(X)
                ensemble_acc = accuracy_score(y, final_preds)
                print(f"[ENSEMBLE] Accuracy: {ensemble_acc:.4f}")

                nsr_articles = nsr['title_text'].tolist()
                X_nsr = news_filter.vectorizer.transform(nsr['title_text'].astype(str).tolist()).toarray()
                filter_results = news_filter.filter_articles_for_llm(nsr_articles, X_nsr, df=nsr)
                df_approved = filter_results["ingest_into_llm"]

                with open(approved_cache_path, "w", encoding="utf-8") as f:
                    json.dump(df_approved, f, ensure_ascii=False, indent=2)
                print(f"[NewsFilter] Saved {len(df_approved)} approved articles to {approved_cache_path}.")
         
            print("Running LLM Extraction Layer")
            

            extractor = LLMSemanticExtractionLayer(threshold=0.75, top_k=5)
            test_query = "Assess the net impact of recent Fed rate cut signals and tech sector chip export restrictions on SPY valuation and trader sentiment."
            batch_id = "run_batch_001"

            class DummyExtractionResult:
                def __init__(self):
                    self.Escore = [0.2, 0.5, 0.3]           # [fear, greed, panic]
                    self.Bscore = [0.6, 0.1, 0.3]           # [buying, selling, holding]
                    self.Nmatrix = [[0.8, 0.2], [0.1, 0.9]] # 2x2 market state matrix

            cached_vectors = firebase.fetch_extracted_features(batch_id)
            if cached_vectors:
                print("[Firebase] Using cached sentiment feature vectors.")
                class CachedExtractionResult:
                    def __init__(self, data):
                        self.Escore = data.get("Escore")
                        self.Bscore = data.get("Bscore")
                        self.Nmatrix = data.get("Nmatrix")
                result_vectors = CachedExtractionResult(cached_vectors)
            else:
                print("[Firebase] No cache found. Running extraction...")
                try:
                    documents = [ Document(id=str(i), content=content) for i, content in enumerate(df_approved) ]
                    extractor.index_documents(documents)
                    result_vectors = extractor.semantic_extraction(query=test_query, max_iterations=3)
                except Exception as e:
                    print(f"ERRORs: {e}")
                    result_vectors = DummyExtractionResult()

                firebase.store_extracted_features(
                    batch_id=batch_id,
                    e_score=result_vectors.Escore,
                    b_score=result_vectors.Bscore,
                    n_matrix=result_vectors.Nmatrix
                )

            self.result_vectors = result_vectors

            print("\n--- Final Extracted Vectors (R_extract) ---")
            print("Escore (Fear/Greed/Panic) :", result_vectors.Escore)
            print("Bscore (Buy/Sell/Hold)    :", result_vectors.Bscore)
            print("Nmatrix (Market State 2x2):", result_vectors.Nmatrix)

            print("Running Data Preprocessing for numerical features")
            cache_path_m = 'market_cache.parquet'
            
            if not os.path.exists(cache_path_m):
                mp = retrieval.import_data('mp').copy()
                yc = retrieval.import_data('yc').copy()
                mi = retrieval.import_data('mi').copy()
                df = processing.forward_uphill_sampling(macro_df=mi, market_df=mp, yield_df=yc, date='date')
                dt = processing.compute_derived_features(df=df)
                df = dt.df
                df = processing.scaling(df=df)
                df = df.replace([np.inf, -np.inf], np.nan).dropna()

                total_length = len(mp)
                print(total_length)

                print(df.columns.tolist())
                print("\n--- Dataframe Shape ---")
                print(df.shape)
                df.to_parquet(cache_path_m)
                print("Processed cached locally.")
            else:
                df = pd.read_parquet(cache_path_m)
                df = df.dropna()
                
                # Extra safety sanitization
                df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                print(f"Loaded from local cache, cleaned burn-in rows, and sanitized. Shape: {df.shape}")


            batch_size = min(50, len(df) - 1)
            seq_len = min(20, len(df))
            macro_dim = 22
            market_dim = 19
            sentiment_dim = 10
            total_features = macro_dim + market_dim + sentiment_dim

            macro_cols = ["gs10","gs2","gs3m","gs1","gs5","gs30","t10y2y","t10y3m","t10y2y_inverted",
                                        "t10y3m_inverted", "unemployment_rate", "initial_claims", "unemp_3m_avg", "sahm_rule_indicator", 
                                        "sahm_triggered","claims_yoy_pct", "cpi_all_items", "core_cpi", "core_pce", "cpi_yoy_pct",         
                                        "core_cpi_yoy_pct", "core_pce_yoy_pct"]
                        
            market_cols = ["spy_open", "spy_high", "spy_low", "spy_close", "spy_volume",
                            "spy_return_1d", "spy_gap_pct", "spy_range_pct", "spy_return_5d", "spy_return_20d",
                            "vix_close", "vix_pct_chg","spy_dist_sma50", "spy_dist_sma200", "spy_rsi_14", "spy_vol_ratio_20d","spy_close_log", "spy_open_log", "spy_volume_log"]


            total_len = len(df)
            train_end = int(total_len * 0.70)
            val_end = int(total_len * 0.85)

            train_df = df.iloc[:train_end].copy()
            val_df = df.iloc[train_end:val_end].copy()
            test_df = df.iloc[val_end:].copy()
        
            # 1. Targets are raw percentage returns and are never scaled. spy_return_next1d[t] = (close[t+1] - close[t]) / close[t] * 100, so the window covering rows i..i+seq_len-1 is paired with targets[i + seq_len - 1].
            targets_all = df['spy_return_next1d'].values.astype(np.float32)

            scale_cols = macro_cols + market_cols
            scaler = StandardScaler()
            train_df[scale_cols] = scaler.fit_transform(train_df[scale_cols])
            val_df[scale_cols] = scaler.transform(val_df[scale_cols])
            test_df[scale_cols] = scaler.transform(test_df[scale_cols])
            

            print("2. Executing Dynamic Feature-Gating Fusion (Formulas 17-19)...")
            sentiment_feature_names = [
                "article_count", "mean_compound", "weighted_compound", "sent_ema3",
                "sent_ema10", "sent_momentum", "pct_negative", "pct_positive",
                "std_compound", "max_compound",
            ]
            vader_feature_names = sentiment_feature_names

            # LLM snapshot vector (10 numbers) - primary per assignment guidelines.
            sentiment_vector = result_vectors.Escore + result_vectors.Bscore + [val for row in result_vectors.Nmatrix for val in row]
            sentiment_vector = [float(v) for v in sentiment_vector[:sentiment_dim]]
            while len(sentiment_vector) < sentiment_dim:
                sentiment_vector.append(0.0)
            llm_vec = np.array(sentiment_vector, dtype=np.float32)

            sentiment_panel = None
            sentiment_source = "zeros"
            vader_panel = None

            # VADER daily panel (forward-filled) - fills the majority of rows.
            vader_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "csv", "sentiment_market_panel.csv"
            )
            if os.path.exists(vader_path) and isinstance(df.index, pd.DatetimeIndex):
                try:
                    vpanel = pd.read_csv(vader_path, parse_dates=["date"]).set_index("date").sort_index()
                    vpanel = vpanel[~vpanel.index.duplicated(keep="last")]
                    usable = [c for c in vader_feature_names if c in vpanel.columns]
                    if len(usable) == sentiment_dim:
                        vpanel = vpanel[usable].apply(pd.to_numeric, errors="coerce")
                        vpanel = vpanel.reindex(df.index, method="ffill").ffill().bfill()
                        vader_panel = vpanel.values.astype(np.float32)
                        vader_feature_names = usable
                        regimes = int((np.diff(vader_panel[:, 1]) != 0).sum())
                        print(f"[Sentiment] VADER daily panel aligned to {len(df)} rows "
                              f"with {len(usable)} channels ({regimes} sentiment changes).")
                    else:
                        print(f"[Sentiment] VADER panel exposes {len(usable)}/{sentiment_dim} channels; "
                              f"using zeros for non-LLM rows.")
                except Exception as e:
                    print(f"[Sentiment] VADER panel unavailable ({e}); using zeros for non-LLM rows.")
            else:
                print("[Sentiment] No dated index or VADER panel file; using zeros for non-LLM rows.")

            # Hybrid panel: LLM on the first 7 days (forward-filled), VADER on the rest.
            n = len(df)
            if vader_panel is not None:
                panel = vader_panel.copy()
            else:
                panel = np.zeros((n, sentiment_dim), dtype=np.float32)
            window = min(7, n)
            panel[:window] = llm_vec.reshape(1, -1)
            sentiment_panel = panel
            sentiment_feature_names = (vader_feature_names if vader_panel is not None
                                       else sentiment_feature_names)
            sentiment_source = "LLM 7d + VADER daily"
            print(f"[Sentiment] Hybrid stream: LLM on first {window} days, VADER on the rest.")
            print(f"[Sentiment] Source used: {sentiment_source}.")

            scaled_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

            
            all_feature_cols = macro_cols + market_cols 
            num_windows = len(df) - seq_len  
            macro_arr = scaled_df[macro_cols].values.astype(np.float32)
            market_arr = scaled_df[market_cols].values.astype(np.float32)
            if sentiment_panel is not None and len(sentiment_panel) == len(df):
                # Scale sentiment on the TRAIN split only, then apply to val/test (no leakage).
                sent_scaler = StandardScaler()
                sent_arr = np.empty_like(sentiment_panel, dtype=np.float32)
                sent_arr[:train_end] = sent_scaler.fit_transform(sentiment_panel[:train_end]).astype(np.float32)
                sent_arr[train_end:] = sent_scaler.transform(sentiment_panel[train_end:]).astype(np.float32)
            else:
                # Last resort: zeros.
                fallback_vec = [0.0] * sentiment_dim
                sent_arr = np.tile(np.array(fallback_vec, dtype=np.float32), (len(df), 1))
                sentiment_source = "zeros"
                print("[Sentiment] Using zeros (no panel available).")

            x_macro = torch.tensor(
                np.stack([macro_arr[i : i + seq_len] for i in range(num_windows)]),
                dtype=torch.float32,
            )
            x_market = torch.tensor(
                np.stack([market_arr[i : i + seq_len] for i in range(num_windows)]),
                dtype=torch.float32,
            )
            x_sentiment = torch.tensor(
                np.stack([sent_arr[i : i + seq_len] for i in range(num_windows)]),
                dtype=torch.float32,
            )

            # 2. Window/target alignment.
            train_window_count = train_end - seq_len
            x_macro_train = x_macro[:train_window_count]
            x_market_train = x_market[:train_window_count]
            x_sentiment_train = x_sentiment[:train_window_count]

            y_train_arr = targets_all[seq_len - 1 : train_end - 1]
            y_train_tensor = torch.tensor(y_train_arr, dtype=torch.float32)

            test_start_idx = val_end - seq_len + 1
            x_macro_test = x_macro[test_start_idx:]
            x_market_test = x_market[test_start_idx:]
            x_sentiment_test = x_sentiment[test_start_idx:]

            y_test_arr = targets_all[val_end : len(df) - 1]
            y_test_tensor = torch.tensor(y_test_arr, dtype=torch.float32)

            assert len(x_macro_train) == len(y_train_tensor), (len(x_macro_train), len(y_train_tensor))
            assert len(x_macro_test) == len(y_test_tensor), (len(x_macro_test), len(y_test_tensor))

            actual_macro_dim = x_macro.shape[-1]
            actual_market_dim = x_market.shape[-1]
            actual_sentiment_dim = x_sentiment.shape[-1]
            actual_total_features = actual_macro_dim + actual_market_dim + actual_sentiment_dim

            print(f"Detected Dimensions -> Macro: {actual_macro_dim}, Market: {actual_market_dim}, Sentiment: {actual_sentiment_dim}, Total: {actual_total_features}")
            print(
                f"Alignment -> train windows={len(x_macro_train)} / train targets={len(y_train_tensor)} | "
                f"test windows={len(x_macro_test)} / test targets={len(y_test_tensor)} "
                f"(first test target row={val_end}, first test window ends at row {test_start_idx + seq_len - 1})"
            )

            no_skill = Testing.no_skill_baselines(y_train_arr, y_test_arr)
            scale_line = (
                f"Target scale: one-day percent return, not standardised | "
                f"train std {no_skill['train_std']:.4f}% | test std {no_skill['test_std']:.4f}% | "
                f"no-skill test RMSE {no_skill['rmse_mean_predictor']:.4f}% (predict train mean) "
                f"vs {no_skill['rmse_zero_predictor']:.4f}% (predict zero) | "
                f"MAE {no_skill['mae_mean_predictor']:.4f}% (predict train mean) "
                f"vs {no_skill['mae_zero_predictor']:.4f}% (predict zero)"
            )
            print(scale_line)
            log(scale_line)

            # ==========================================
            # PHASE 1: 30 INDEPENDENT RUNS 
            # ==========================================
            num_runs = 30
            epochs = 20
            run_seed_base = 0
            arm_key = "with_semantic"
            metric_keys = ["mse", "rmse", "mae", "smape", "directional_accuracy"]

            print("4. Initializing Testing...")
            test = Testing()

            print("df len:", len(df), "train_end:", train_end, "val_end:", val_end, "seq_len:", seq_len)
            print("x_macro_train:", x_macro_train.shape, "y_train_tensor:", y_train_tensor.shape)
            print("x_macro_test :", x_macro_test.shape, "test_df len  :", len(test_df))

            sweep_data = {
                "x_macro_train": x_macro_train,
                "x_market_train": x_market_train,
                "x_sent_train": x_sentiment_train,
                "y_train": y_train_tensor,
                "x_macro_test": x_macro_test,
                "x_market_test": x_market_test,
                "x_sent_test": x_sentiment_test,
                "y_test": y_test_tensor,
            }
            sweep_dims = {
                "macro": actual_macro_dim,
                "market": actual_market_dim,
                "sent": actual_sentiment_dim,
            }

            seeds = [run_seed_base + i for i in range(1, num_runs + 1)]
            tasks = [(seed, arm_key, False, False) for seed in seeds]
            workers = max(1, min(4, os.cpu_count() or 1))

            heading = (
                f"--- Phase 1: {num_runs} independent runs (+ semantic, seed {run_seed_base} + i, "
                f"fresh init + {epochs} epochs each, {workers} worker processes) ---"
            )
            print("\n" + heading)
            log(heading)

            run_metrics = {name: [] for name in metric_keys}

            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_sweep_init,
                initargs=({"data": sweep_data, "dims": sweep_dims, "epochs": epochs},),
            ) as pool:
                for result in pool.map(sweep_task, tasks):
                    m = result["metrics"]
                    for name in metric_keys:
                        run_metrics[name].append(m[name])
                    line = (
                        f"--- Run {seeds.index(result['seed']) + 1:>2} [{result['arm']:<13}] "
                        f"seed={result['seed']:>2} | MSE={m['mse']:.6f} | "
                        f"RMSE={m['rmse']:.4f}% | MAE={m['mae']:.4f}% | "
                        f"SMAPE={m['smape']:.4f}% | Acc={m['directional_accuracy']:.2f}%"
                    )
                    print(line)
                    log(line)

            print(f"\n--- Final Test Set Evaluation Results ({num_runs} independent runs) ---")
            log(f"--- Final Test Set Evaluation Results ({num_runs} independent runs) ---")
            stats = {
                name: (float(np.mean(values)), float(np.std(values)))
                for name, values in run_metrics.items()
            }
            summary_line = (
                f"[{arm_key}] MSE {stats['mse'][0]:.6f} +/- {stats['mse'][1]:.6f} | "
                f"RMSE {stats['rmse'][0]:.4f} +/- {stats['rmse'][1]:.4f}% | "
                f"MAE {stats['mae'][0]:.4f} +/- {stats['mae'][1]:.4f}% | "
                f"SMAPE {stats['smape'][0]:.4f} +/- {stats['smape'][1]:.4f}% | "
                f"Acc {stats['directional_accuracy'][0]:.2f} +/- "
                f"{stats['directional_accuracy'][1]:.2f}%"
            )
            skill = 100.0 * (1.0 - stats["rmse"][0] / no_skill["rmse_mean_predictor"])
            summary_line += f" | skill vs mean predictor {skill:+.1f}%"
            print(summary_line)
            log(summary_line)

            mse_arr = np.array(run_metrics["mse"])
            rmse_arr = np.array(run_metrics["rmse"])
            mae_arr = np.array(run_metrics["mae"])
            mape_arr = np.array(run_metrics["smape"])
            acc_arr = np.array(run_metrics["directional_accuracy"])

            # ==========================================
            # PHASE 2: BENCHMARK MODEL (Hybrid model)
            # ==========================================
            benchmark_seed = run_seed_base + num_runs + 1
            heading = (
                f"--- Phase 2: hybrid benchmark training pass (+ semantic, "
                f"seed {benchmark_seed}) ---"
            )
            print("\n" + heading)
            log(heading)
            fusion_layer, ssm_layer, proj_market, proj_context = build_layers(
                sweep_dims, benchmark_seed, True
            )
            bench_loss = train_layers(
                [fusion_layer, ssm_layer, proj_market, proj_context],
                sweep_data,
                epochs,
                True,
                verbose=True,
            )
            bench_metrics = test.evaluate_model(
                fusion_layer, ssm_layer, proj_market, proj_context,
                x_macro_test, x_market_test, x_sentiment_test, y_test_tensor.numpy(),
            )
            print("--- Benchmark model test evaluation (single run) ---")
            print(f"MSE      : {bench_metrics['mse']:.6f}")
            print(f"RMSE     : {bench_metrics['rmse']:.4f}%")
            print(f"MAE      : {bench_metrics['mae']:.4f}%")
            print(f"SMAPE    : {bench_metrics['smape']:.4f}%")
            print(f"DirAcc   : {bench_metrics['directional_accuracy']:.2f}%")
            log(f"Benchmark model (seed {benchmark_seed}) -> MSE={bench_metrics['mse']:.6f} | "
                f"RMSE={bench_metrics['rmse']:.4f}% | MAE={bench_metrics['mae']:.4f}% | "
                f"SMAPE={bench_metrics['smape']:.4f}% | "
                f"Acc={bench_metrics['directional_accuracy']:.2f}%")
            bench_skill = 100.0 * (
                1.0 - float(bench_metrics["rmse"]) / no_skill["rmse_mean_predictor"]
            )
            print(f"Benchmark skill vs predict-train-mean: {bench_skill:+.2f}% "
                  f"(positive means the model beats the mean predictor)")
            log(f"Benchmark skill vs predict-train-mean: {bench_skill:+.2f}%")

            # ==========================================
            # Phase 3: gating fusion ablation test (SSM)
            # ==========================================
            gating_seed = benchmark_seed
            gating_heading = (
                f"--- Core ML Ablation: SSM with / without DynamicFeatureGating "
                f"(seed {gating_seed}, {epochs} epochs, same windows and split) ---"
            )
            print("\n" + gating_heading)
            log(gating_heading)
            assert sweep_data["x_macro_test"] is x_macro_test
            assert sweep_data["x_market_test"] is x_market_test
            assert sweep_data["x_sent_test"] is x_sentiment_test
            assert sweep_data["y_test"] is y_test_tensor
            print(f"Scored slice: {len(y_test_tensor)} test windows, "
                  f"{actual_total_features} features, identical tensors for all three arms")

            core_layers = build_layers(sweep_dims, gating_seed, True)
            core_loss = train_core_only(core_layers, sweep_data, epochs, True, verbose=True)
            core_metrics = evaluate_core_only(core_layers, sweep_data, True)
            print(f"SSM-only final training loss: {core_loss:.6f}")

            fixed_layers = build_layers(sweep_dims, gating_seed, True)
            fixed_loss = train_fusion_fixed_gate(
                fixed_layers, sweep_data, epochs, True, verbose=True
            )
            fixed_metrics = evaluate_fixed_gate(fixed_layers, sweep_data, True)
            print(f"Fixed-gate final training loss: {fixed_loss:.6f}")

            print("\n--- Core SSM ablation: learned gate vs. fixed gate vs. no fusion path "
                  "(identical seed, data and epochs) ---")
            print(f"{'Metric':<10}{'learned_gate':>16}{'fixed_gate':>14}{'no_fusion':>13}")
            for label, key in [
                ("MSE", "mse"),
                ("RMSE", "rmse"),
                ("MAE", "mae"),
                ("SMAPE", "smape"),
                ("DirAcc", "directional_accuracy"),
            ]:
                print(f"{label:<10}{float(bench_metrics[key]):>16.4f}"
                      f"{float(fixed_metrics[key]):>14.4f}"
                      f"{float(core_metrics[key]):>13.4f}")

            print("\n--- Ablation diagnostics (test split) ---")
            print(f"{'arm':<22}{'gate mean':>11}{'gate sd':>9}{'gate min':>10}"
                  f"{'gate max':>9}{'|O| rms':>9}{'raw rms':>9}"
                  f"{'delta mean':>12}{'delta max':>11}")
            diagnostics = {}
            for arm_name, arm_layers, arm_mode in (
                ("learned gate (DFG)", [fusion_layer, ssm_layer, proj_market, proj_context],
                 "learned"),
                ("fixed 0.5 gate", fixed_layers, "fixed"),
                ("no fusion path", core_layers, "none"),
            ):
                stats = gating_diagnostics(arm_layers, sweep_data, True, mode=arm_mode)
                diagnostics[arm_mode] = stats
                print(f"{arm_name:<22}{stats['gate_mean']:>11.4f}{stats['gate_sd']:>9.4f}"
                      f"{stats['gate_min']:>10.4f}{stats['gate_max']:>9.4f}"
                      f"{stats['o_rms']:>9.3f}{stats['raw_rms']:>9.3f}"
                      f"{stats['delta_mean']:>12.4f}{stats['delta_max']:>11.4f}")

            print(f"Train -> test MSE gap: learned gate {bench_loss:.4f} -> "
                  f"{float(bench_metrics['mse']):.4f} | fixed gate {fixed_loss:.4f} -> "
                  f"{float(fixed_metrics['mse']):.4f} | no fusion {core_loss:.4f} -> "
                  f"{float(core_metrics['mse']):.4f}")
            gate_sd = diagnostics["learned"]["gate_sd"]
            if gate_sd < 0.02:
                print("Reading: the learned gate barely moves off its 0.5 initialisation "
                      f"(sd {gate_sd:.4f}), so it is not re-routing any stream; the "
                      "learned-gate and fixed-gate arms are effectively the same model.")
            else:
                print(f"Reading: the learned gate varies across channels, days and windows "
                      f"(sd {gate_sd:.4f}), so it is genuinely re-weighting the streams.")

            learned_vs_fixed_rmse = (float(fixed_metrics["rmse"])
                                     - float(bench_metrics["rmse"]))
            learned_vs_core_rmse = (float(core_metrics["rmse"])
                                    - float(bench_metrics["rmse"]))
            learned_vs_fixed_mse = (float(fixed_metrics["mse"])
                                    - float(bench_metrics["mse"]))
            learned_vs_core_mse = (float(core_metrics["mse"])
                                   - float(bench_metrics["mse"]))
            gating_dir_delta = (float(bench_metrics["directional_accuracy"])
                                - float(core_metrics["directional_accuracy"]))

            gating_summary = (
                f"Core ML ablation (seed {gating_seed}, {epochs} epochs, "
                f"{actual_total_features} features) -> "
                f"RMSE learned gate {bench_metrics['rmse']:.4f} vs fixed gate "
                f"{fixed_metrics['rmse']:.4f} ({learned_vs_fixed_rmse:+.4f}) vs no fusion "
                f"{core_metrics['rmse']:.4f} ({learned_vs_core_rmse:+.4f}) | "
                f"MSE learned gate {bench_metrics['mse']:.6f} vs fixed gate "
                f"{fixed_metrics['mse']:.6f} ({learned_vs_fixed_mse:+.6f}) vs no fusion "
                f"{core_metrics['mse']:.6f} ({learned_vs_core_mse:+.6f}) | "
                f"DirAcc learned gate {bench_metrics['directional_accuracy']:.2f}% vs no "
                f"fusion {core_metrics['directional_accuracy']:.2f}% "
                f"({gating_dir_delta:+.2f} pts) | learned gate "
                f"{'beats' if learned_vs_fixed_rmse > 0 else 'trails'} the fixed gate on RMSE"
            )
            print("\n" + gating_summary)
            log(gating_summary)

            # ==========================================
            # Phase 2: BENCHMARK EVALUATIONS + Phase 3: Dynamic gating ablation test
            # ==========================================
            feature_cols = [col for col in df.columns if col not in ['date', 'spy_return_next1d']]

            X_train_seq, y_train_seq = test.get_sequence_tensors(train_df, feature_cols, seq_len=seq_len)
            X_test_seq, y_test_seq = test.get_sequence_tensors(test_df, feature_cols, seq_len=seq_len)
            gating_inputs = {
                "train": (x_macro_train, x_market_train, x_sentiment_train, y_train_tensor),
                "test": (x_macro_test, x_market_test, x_sentiment_test, y_test_tensor),
            }

            # LSTM model
            lstm_res = test.evaluate_lstm(X_train_seq, y_train_seq, X_test_seq, y_test_seq, input_dim=len(feature_cols), gating=gating_inputs)
            print("\n--- Long Short-Term Memory (LSTM) Evaluation ---")
            print(f"Model       : {lstm_res['model']}")
            print(f"MSE         : {lstm_res['mse']:.6f}")
            print(f"RMSE        : {lstm_res['rmse']:.4f}")
            print(f"MAE         : {lstm_res['mae']:.4f}")
            print(f"Symmetric MAPE (SMAPE)                  : {lstm_res['smape']:.4f}%")
            print(f"Accuracy    : {lstm_res['directional_accuracy']:.4f}")

            gated = lstm_res.get("gated") if isinstance(lstm_res, dict) else None
            if isinstance(gated, dict):
                print("\n--- Long Short-Term Memory (LSTM) + DynamicFeatureGating ---")
                print(f"Model       : {gated['model']}")
                print(f"MSE         : {gated['mse']:.6f}")
                print(f"RMSE        : {gated['rmse']:.4f}")
                print(f"MAE         : {gated['mae']:.4f}")
                print(f"Symmetric MAPE (SMAPE)                  : {gated['smape']:.4f}%")
                print(f"Accuracy    : {gated['directional_accuracy']:.4f}")

            # GRU model
            gru_res = test.evaluate_gru(X_train_seq, y_train_seq, X_test_seq, y_test_seq, input_dim=len(feature_cols), gating=gating_inputs)
            print("\n--- Gated Recurrent Unit (GRU) Evaluation ---")
            print(f"Model       : {gru_res['model']}")
            print(f"MSE         : {gru_res['mse']:.6f}")
            print(f"RMSE        : {gru_res['rmse']:.4f}")
            print(f"MAE         : {gru_res['mae']:.4f}")
            print(f"Symmetric MAPE (SMAPE)                  : {gru_res['smape']:.4f}%")
            print(f"Accuracy    : {gru_res['directional_accuracy']:.4f}")

            gated = gru_res.get("gated") if isinstance(gru_res, dict) else None
            if isinstance(gated, dict):
                print("\n--- Gated Recurrent Unit (GRU) + DynamicFeatureGating ---")
                print(f"Model       : {gated['model']}")
                print(f"MSE         : {gated['mse']:.6f}")
                print(f"RMSE        : {gated['rmse']:.4f}")
                print(f"MAE         : {gated['mae']:.4f}")
                print(f"Symmetric MAPE (SMAPE)                  : {gated['smape']:.4f}%")
                print(f"Accuracy    : {gated['directional_accuracy']:.4f}")
            

            # Vanilla Transformer model
            trans_res = test.evaluate_vanilla_transformer(train_df, test_df, feature_cols=feature_cols, seq_len=seq_len, gating=gating_inputs)

            if trans_res is not None:
                print("\n--- Vanilla Transformer Evaluation ---")
                print(f"Model       : {trans_res['model']}")
                print(f"MSE         : {trans_res['mse']:.6f}")
                print(f"RMSE        : {trans_res['rmse']:.4f}")
                print(f"MAE         : {trans_res['mae']:.4f}")
                print(f"Symmetric MAPE (SMAPE): {trans_res['smape']:.4f}%")
                print(f"Accuracy    : {trans_res['directional_accuracy']:.2f}%")


                gated = trans_res.get("gated") if isinstance(trans_res, dict) else None
                if isinstance(gated, dict):
                    print("\n--- Vanilla Transformer Evaluation + DynamicFeatureGating ---")
                    print(f"Model       : {gated['model']}")
                    print(f"MSE         : {gated['mse']:.6f}")
                    print(f"RMSE        : {gated['rmse']:.4f}")
                    print(f"MAE         : {gated['mae']:.4f}")
                    print(f"Symmetric MAPE (SMAPE)                  : {gated['smape']:.4f}%")
                    print(f"Accuracy    : {gated['directional_accuracy']:.4f}")
                
            else:
                print("\n--- Vanilla Transformer Evaluation Skipped (Test set too small) ---")

            # Standalone Mamba model
            mamba_res = test.evaluate_mamba_benchmark(train_df, test_df, feature_cols=feature_cols, seq_len=seq_len)
            if mamba_res:
                print("\n--- Standalone Mamba-based Model Evaluation ---")
                print(f"Model       : {mamba_res['model']}")
                print(f"MSE         : {mamba_res['mse']:.6f}")
                print(f"RMSE        : {mamba_res['rmse']:.4f}")
                print(f"MAE         : {mamba_res['mae']:.4f}")
                print(f"Symmetric MAPE (SMAPE): {mamba_res['smape']:.4f}%")
                print(f"Accuracy    : {mamba_res['directional_accuracy']:.4f}")
                log(f"Standalone Mamba -> {mamba_res}")

            # Random Forest model
            rf_res = test.evaluate_random_forest(train_df, test_df, feature_cols=feature_cols)
            print("\n--- Random Forest Model Evaluation ---")
            print(f"Model       : {rf_res['model']}")
            print(f"MSE         : {rf_res['mse']:.6f}")
            print(f"RMSE        : {rf_res['rmse']:.4f}")
            print(f"MAE         : {rf_res['mae']:.4f}")
            print(f"Symmetric MAPE (SMAPE)                  : {rf_res['smape']:.4f}%")
            print(f"Accuracy    : {rf_res['directional_accuracy']:.4f}")
            log(f"Random Forest -> {rf_res}")

            fusion_layer.eval()
            ssm_layer.eval()
            proj_market.eval()
            proj_context.eval()

            with torch.no_grad():
                h_t = proj_market(x_market)
                h_c = proj_context(torch.cat([x_macro, x_sentiment], dim=-1))
                O, g_weights = fusion_layer(x_macro, x_market, x_sentiment, h_t, h_c)
                # delta_t is driven by the macro+market block, not by sentiment.
                delta_src = torch.cat([x_macro, x_market], dim=-1)
                p_hat, y_seq = ssm_layer(O, g_weights, delta_input=delta_src)

          
            g_flat = (g_weights.reshape(-1, g_weights.shape[-1]).mean(dim=0)
                      .detach().cpu().numpy())

            macro_g = g_flat[:actual_macro_dim]
            market_g = g_flat[actual_macro_dim : actual_macro_dim + actual_market_dim]
            sentiment_g = g_flat[actual_macro_dim + actual_market_dim:]

            print("\n--- Stream-Level Gating Importance ---")
            print(f"Macro Stream Avg Weight      : {macro_g.mean():.4f}")
            print(f"Market Stream Avg Weight     : {market_g.mean():.4f}")
            print(f"Sentiment Stream Avg Weight  : {sentiment_g.mean():.4f}")

            print("3. Executing Core Structured SSM Layer (Formulas 20-25)...")
            print(f"    -> SSM State Trajectory Shape (y): {y_seq.shape}")
            print(f"    -> Predicted Next-Step Price (p_hat): {p_hat.shape}")

            print("Running XAI LIME Post-Processing Audit Layer (Formula 26) & 12-Month Rolling Forecasting Loop...")
            historical_data = scaled_df[all_feature_cols].values.astype(np.float32)
            full_matrix = np.hstack([historical_data, sent_arr]).astype(np.float32)
            feature_names = all_feature_cols + sentiment_feature_names

            windows_3d = np.array(
            [full_matrix[i - seq_len : i] for i in range(seq_len, len(full_matrix))],
            dtype=np.float64,
            )

            lime_background_windows = np.nan_to_num(
                windows_3d, nan=0.0, posinf=0.0, neginf=0.0
            )

            xai_layer = XAIProcessing(
                training_data=lime_background_windows,
                feature_names=feature_names,
                proj_market=proj_market,
                proj_context=proj_context,
                macro_dim=actual_macro_dim,
                market_dim=actual_market_dim,
                seq_length=seq_len,
            )

            combined_tensor = torch.cat(
                [
                    torch.tensor(macro_arr[-seq_len:], dtype=torch.float32),
                    torch.tensor(market_arr[-seq_len:], dtype=torch.float32),
                    torch.tensor(sent_arr[-seq_len:], dtype=torch.float32),
                ],
                dim=-1,
            ).unsqueeze(0)

            price_bridge = self._fit_price_bridge(market_arr, targets_all, market_cols, train_end)
            if price_bridge["levels"]:
                print("[Forecast] Price bridge fitted: " + "; ".join(price_bridge["notes"].values()))
            else:
                print("[Forecast] [Warning] Price bridge fit failed; price channels stay frozen.")

            val_window_start = train_end - seq_len + 1
            val_window_stop = val_end - seq_len + 1
            x_macro_val = x_macro[val_window_start:val_window_stop]
            x_market_val = x_market[val_window_start:val_window_stop]
            x_sentiment_val = x_sentiment[val_window_start:val_window_stop]
            y_val_tensor = torch.tensor(targets_all[train_end:val_end], dtype=torch.float32)
            forecast_bias_pct = 0.0
            monthly_cap_pct = 10.0
            if len(y_val_tensor) > 0 and len(x_macro_val) == len(y_val_tensor):
                forecast_bias_pct, bias_stats = self._calibrate_daily_bias(
                    fusion_layer, ssm_layer, proj_market, proj_context,
                    x_macro_val, x_market_val, x_sentiment_val, y_val_tensor,
                )
                print(
                    f"[Forecast] Daily drift calibration on {bias_stats['n']} validation windows: "
                    f"mean predicted {bias_stats['mean_pred']:+.4f}% vs realised "
                    f"{bias_stats['mean_actual']:+.4f}% -> removing {forecast_bias_pct:+.4f}%/day."
                )
            else:
                print("[Forecast] [Warning] Validation windows unavailable; no drift calibration.")

            # --- 12-MONTH ROLLING FORECAST & DYNAMIC SENTIMENT PIPELINE ---
            forecast_horizon = 12
            monthly_results = []
            current_tensor = combined_tensor[-1:].clone()
            last_actual_close = self._raw_last_close(df.index[-1]) or float(df["spy_close"].iloc[-1])
            current_projected_price = last_actual_close
            dynamic_sentiment_vector = sentiment_vector
            trading_days_per_month = 21

            #updating the market context every month 
            ''' 
            for month in range(1, forecast_horizon + 1):
                print(f"\n==============================")
                print(f" Forecasting Horizon: Month {month} / {forecast_horizon}")
                print(f"==============================")
                
                
                # --- DYNAMIC MONTHLY SENTIMENT EXTRACTION ---
                # Simulate or fetch month-specific query/news context (e.g., evolving macroeconomic conditions)
                monthly_query = f"{test_query} - Month {month} forecast adjustment reflecting dynamic news flow."
                
                try:
                    # Re-run semantic extraction for the current month's context
                    monthly_extracted = extractor.semantic_extraction(query=monthly_query, max_iterations=2)
                    dynamic_sentiment_vector = (
                        monthly_extracted.Escore + 
                        monthly_extracted.Bscore + 
                        [val for row in monthly_extracted.Nmatrix for val in row]
                    )
                except Exception as e:
                    print(f"[Warning] Dynamic extraction failed for Month {month} ({e}). Retaining previous sentiment.")
                    dynamic_sentiment_vector = sentiment_vector 
                

                # Update the sentiment channels in your rolling input tensor
                # Assuming the last `sentiment_dim` channels of current_tensor represent sentiment features
                dynamic_sentiment_tensor = torch.tensor(dynamic_sentiment_vector, dtype=torch.float32).repeat(current_tensor.shape[1], 1)
                current_tensor[..., -sentiment_dim:] = dynamic_sentiment_tensor.unsqueeze(0)
                # ---------------------------------------------
                '''
                
            for month in range(1, forecast_horizon + 1):
                print(f"\n==============================")
                print(f" Forecasting Horizon: Month {month} / {forecast_horizon}")
                print(f"==============================")

                cur_x_macro = current_tensor[..., :macro_dim]
                cur_x_market = current_tensor[..., macro_dim : macro_dim + market_dim]
                cur_x_sentiment = current_tensor[..., macro_dim + market_dim:]

                proj_market.eval()
                proj_context.eval()

                with torch.no_grad():
                    cur_h_t = proj_market(cur_x_market)
                    cur_h_c = proj_context(
                        torch.cat([cur_x_macro, cur_x_sentiment], dim=-1)
                        if cur_x_sentiment is not None
                        else cur_x_macro
                    )
                    cur_O, cur_g_weights = fusion_layer(
                        cur_x_macro, cur_x_market, cur_x_sentiment, cur_h_t, cur_h_c
                    )
                    current_p_hat, y_seq = ssm_layer(
                        cur_O, cur_g_weights,
                        delta_input=torch.cat([cur_x_macro, cur_x_market], dim=-1),
                    )
                    pred_tensor_val = current_p_hat.detach().reshape(-1)[-1]
                    # Remove the calibrated drift, so the loop carries only the model's deviation from its average daily error, not that average repeated.
                    predicted_daily_return = float(pred_tensor_val.item()) - forecast_bias_pct
                    # The model is trained on a ONE-DAY percentage return, so a monthly step must compound that daily rate over ~21 trading days instead of treating the daily number as a monthly move (which is what the old loop did 12 times over).
                    predicted_val = ((1.0 + predicted_daily_return / 100.0) ** trading_days_per_month - 1.0) * 100.0

                    # Guard: a single month beyond +/-10% needs a daily move no daily model can support, so it is capped instead of compounding into the price path.
                    if abs(predicted_val) > monthly_cap_pct:
                        print(
                            f"[Forecast] [Cap] Month {month} return {predicted_val:+.2f}% limited "
                            f"to {float(np.sign(predicted_val)) * monthly_cap_pct:+.2f}%."
                        )
                        predicted_val = float(np.sign(predicted_val)) * monthly_cap_pct

                    current_projected_price = current_projected_price * (1 + (predicted_val / 100.0))

                    target_instance = current_tensor.squeeze(0).detach().numpy().flatten()
                    target_instance = np.nan_to_num(target_instance, nan=0.0, posinf=0.0, neginf=0.0)

                    base_window_np = current_tensor[0].detach().cpu().numpy()
                    target_51 = base_window_np[-1].copy()
                    explanation = xai_layer.explain_prediction(
                        fusion_layer, ssm_layer, target_51, base_window_np, num_features=5
                    )

                    month_summary = {
                        "month": month,
                        "predicted_daily_return": predicted_daily_return,
                        "predicted_return": predicted_val,
                        "projected_price": current_projected_price,
                        "top_features": [],
                    }

                    print(f"Predicted Monthly Return (Month {month}): {predicted_val:+.2f}% (daily {predicted_daily_return:+.4f}%)")
                    print(f"Projected SPY Price (Month {month}): ${current_projected_price:.2f}")
                    print("--- LIME Window Attribution (local linear sensitivity, all 20 steps) ---")
                    for info, weight in explanation.as_labelled_list():
                        direction = "Bullish (+)" if weight > 0 else "Bearish (-)"
                        sentence = render_explanation(info, weight, month)
                        print(f"Feature: {info['label']:<38} | Group: {info['group']:<22} | "
                              f"Weight: {weight:+.4f} | Impact: {direction}")
                        print(f"    In plain terms: {sentence} "
                              f"(model input: {info['feature']})")
                        month_summary["top_features"].append(
                            {
                                "feature": info["feature"],
                                "label": info["label"],
                                "group": info["group"],
                                "meaning": info["meaning"],
                                "explanation": sentence,
                                "weight": weight,
                                "direction": direction,
                            }
                        )


                    monthly_results.append(month_summary)
                    next_market_row, monthly_move, moved_channels = self._advance_price_block(
                        current_tensor[0, -1, macro_dim:].detach().cpu().numpy(),
                        price_bridge,
                        market_cols,
                        predicted_daily_return,
                        trading_days=trading_days_per_month,
                    )
                    current_tensor = torch.cat(
                        [current_tensor[:, 1:, :], current_tensor[:, -1:, :]], dim=1
                    )
                    current_tensor[:, -1, macro_dim:] = torch.tensor(
                        next_market_row, dtype=current_tensor.dtype, device=current_tensor.device
                    )

            # ==========================================
            # PHASE 5: XAI ABLATION TEST
            # ==========================================
            print("\n==================================================")
            print(" Post-Loop Feature Ablation Audit (all 12 months forecast)")
            print("==================================================")
            feature_r2_dict = test.compute_feature_target_r2(train_df, feature_cols)
            test.compare_global_r2_with_lime(feature_r2_dict, explanation)

            dt = test.run_feature_degradation_test(
                fusion_layer,
                ssm_layer,
                proj_market,
                proj_context,
                x_macro_test,
                x_market_test,
                x_sentiment_test,
                y_test_tensor.numpy(),
                feature_names,
                monthly_results[-1].get("top_features", []) if monthly_results else [],
                actual_macro_dim,
                actual_market_dim,
                xai_layer=xai_layer,
            )
            print("\n--- XAI DEGRADATION TEST (ablation vs. random baseline) ---")
            print(f"Baseline RMSE            : {dt['baseline_rmse']:.4f}")
            print(f"LIME top-K RMSE          : {dt['degraded_rmse']:.4f} "
                  f"({dt['rmse_increase_pct']:+.2f}%)")
            print(f"Random-K RMSE            : {dt.get('random_rmse_pct_mean', 0.0):+.2f}% "
                  f"(+/- {dt.get('random_rmse_pct_std', 0.0):.2f}%)")
            print(f"LIME bottom-K / last-step: {dt.get('bottom_k_rmse_pct', 0.0):+.2f}% / "
                  f"{dt.get('last_step_rmse_pct', 0.0):+.2f}%")
            print(f"Percentile vs. random    : {dt.get('percentile_vs_random', 0.0):.0f}th "
                  f"(z={dt.get('z_score_vs_random', 0.0):+.2f}) -> {dt.get('verdict', 'n/a')}")
            print(f"Directional accuracy     : baseline {dt.get('baseline_dir_acc', 0.0):.2f}% -> "
                  f"LIME top-K {dt.get('degraded_dir_acc', 0.0):.2f}% "
                  f"({dt.get('dir_acc_change_pts', 0.0):+.2f} pts) | "
                  f"random {dt.get('random_dir_acc_mean', 0.0):.2f}% "
                  f"(+/- {dt.get('random_dir_acc_std', 0.0):.2f}%)")

            # ==========================================
            # PHASE 4: SEMANTIC FEATURE ABLATION 
            # ==========================================
            ablation_seed = benchmark_seed
            with_feature_count = int(actual_macro_dim + actual_market_dim + actual_sentiment_dim)
            without_feature_count = int(actual_macro_dim + actual_market_dim)

            heading = (
                f"--- Semantic Feature Ablation: single paired run (same seed {ablation_seed}) ---"
            )
            print("\n" + heading)
            log(heading)
            print(f"Features -> with_semantic: {with_feature_count} | "
                  f"no_semantic: {without_feature_count} "
                  f"(sentiment channels removed, {actual_sentiment_dim} dropped)")
            print("Target horizon: spy_return_next1d (one trading day). News and tone may "
                  "need days or weeks to reach returns, so a one-day target is a hard test "
                  "for the semantic stream.")

            no_sem_layers = build_layers(sweep_dims, ablation_seed, False)
            no_sem_loss = train_layers(no_sem_layers, sweep_data, epochs, False, verbose=True)
            no_sem_metrics = test.evaluate_model(
                no_sem_layers[0], no_sem_layers[1], no_sem_layers[2], no_sem_layers[3],
                x_macro_test, x_market_test, None, y_test_tensor.numpy(),
            )

            print("\n--- Semantic vs. no-semantic (identical seed, data and epochs) ---")
            print(f"{'Metric':<10}{'with_semantic':>16}{'no_semantic':>14}{'delta':>12}")
            ablation_rows = [
                ("MSE", "mse"),
                ("RMSE", "rmse"),
                ("MAE", "mae"),
                ("SMAPE", "smape"),
                ("DirAcc", "directional_accuracy"),
            ]
            for label, key in ablation_rows:
                with_val = float(bench_metrics[key])
                without_val = float(no_sem_metrics[key])
                print(f"{label:<10}{with_val:>16.4f}{without_val:>14.4f}"
                      f"{without_val - with_val:>+12.4f}")

            rmse_delta = float(no_sem_metrics["rmse"]) - float(bench_metrics["rmse"])
            mse_delta = float(no_sem_metrics["mse"]) - float(bench_metrics["mse"])
            dir_delta = (float(bench_metrics["directional_accuracy"])
                         - float(no_sem_metrics["directional_accuracy"]))
            ablation_summary = (
                f"Semantic ablation (seed {ablation_seed}, {epochs} epochs, "
                f"{with_feature_count} vs {without_feature_count} features) -> "
                f"MSE {bench_metrics['mse']:.6f} vs {no_sem_metrics['mse']:.6f} "
                f"({mse_delta:+.6f}) | "
                f"RMSE {bench_metrics['rmse']:.4f}% vs {no_sem_metrics['rmse']:.4f}% "
                f"({rmse_delta:+.4f}%) | "
                f"DirAcc {bench_metrics['directional_accuracy']:.2f}% vs "
                f"{no_sem_metrics['directional_accuracy']:.2f}% ({dir_delta:+.2f} pts) | "
                f"sentiment {'helps' if rmse_delta > 0 else 'hurts'} RMSE"
            )
            print("\n" + ablation_summary)
            log(ablation_summary)

            completion_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n[SUCCESS] 12-Month Forecasting and XAI Pipeline completed successfully at {completion_time}.")
            log(f"[SUCCESS] Pipeline run completed successfully at {completion_time} "
                f"({len(monthly_results)} forecast months, {num_runs} evaluation runs).")
            self.monthly_results = monthly_results

            latest_sentiment_score = float(result_vectors.Escore[1])
            latest_sentiment_label = (
                "Bullish" if latest_sentiment_score >= 0.5
                else "Bearish" if latest_sentiment_score <= 0.25
                else "Neutral"
            )

            last_month = monthly_results[-1] if monthly_results else {}
            top_feats = last_month.get("top_features", [])
            projected_target = float(last_month.get("projected_price", last_actual_close))

            dashboard_snapshot = {
                "ticker": "SPY",
                "region": "United States",
                "date_range": "12M",
                "predicted_target": round(projected_target, 2),
                "predicted_growth_pct": round(
                    ((projected_target - last_actual_close) / last_actual_close) * 100, 1
                ) if last_actual_close else 0.0,
                "current_price": round(last_actual_close, 2),
                "last_month_change_pct": round(float(last_month.get("predicted_return", 0.0)), 1),
                "model_confidence": int(round(float(acc_arr.mean()))),
                "market_sentiment_score": round(latest_sentiment_score, 2),
                "market_sentiment_label": latest_sentiment_label,
                "labels": [f"M{m['month']}" for m in monthly_results],
                "trajectory": [round(float(m["projected_price"]), 2) for m in monthly_results],
                "forecast_explanations": [
                    "LIME terms below are local linear sensitivity for each forecast window, "
                    "not a ranking of proven out-of-sample error drivers."
                ] + [
                    f"Month {m['month']} projected return: {m['predicted_return']:+.2f}% (${m['projected_price']:.2f})."
                    for m in monthly_results[::4]
                ],
                "feature_labels": [f.get("label") or f["feature"] for f in top_feats[:5]],
                "feature_weights": [round(float(f["weight"]), 4) for f in top_feats[:5]],
                "feature_explanations": [
                    f.get("explanation")
                    or (
                        f"{f.get('label') or f['feature']} ({f['weight']:+.4f}, {f['direction']}): "
                        f"{(f.get('meaning') or 'local LIME sensitivity for this forecast window').rstrip('.')} "
                        f"[model input: {f['feature']}]"
                    )
                    for f in top_feats[:5]
                ],
            }

            snapshot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_latest.json")
            with open(snapshot_path, "w", encoding="utf-8") as f:
                json.dump(dashboard_snapshot, f, indent=2)
            print(f"[Dashboard] Saved snapshot to {snapshot_path}")

            # Also rewrite the web dashboard's results cache, so the interface always serves the prediction from the run that just finished instead of a stale snapshot.
            results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_results.json")

            def _json_ready(value):
                if isinstance(value, dict):
                    return {key: _json_ready(item) for key, item in value.items()}
                if isinstance(value, (list, tuple)):
                    return [_json_ready(item) for item in value]
                if hasattr(value, "item"):
                    return value.item()
                return value

            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "monthly_results": _json_ready(monthly_results),
                        "sentiment": {
                            "escore": [float(v) for v in (result_vectors.Escore or [])],
                            "bscore": [float(v) for v in (result_vectors.Bscore or [])],
                        },
                        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    f,
                    indent=2,
                )
            print(f"[Dashboard] Saved results cache to {results_path}")

            return monthly_results
        
        finally:
            log_file.close()
            

#TESING ONLY
if __name__ == "__main__":
    controller = MainController()
    controller.run()
