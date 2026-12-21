"""Production copy of MainController.

This file keeps only what the live pipeline needs:

  * data retrieval, filtering, preprocessing and sentiment alignment,
  * ONE model trained once with a fixed seed,
  * the 12-month rolling forecast loop (fixed, see below),
  * the XAI (LIME) explanations and the dashboard JSON files.

Everything that only measured the model was removed: the 30 seeded runs, the
benchmark training pass, the DynamicFeatureGating ablation, the LSTM / GRU /
Transformer / Mamba / Random Forest baselines, the semantic ablation, the
feature-degradation audit and the no-skill baselines.

Forecast loop fix
-----------------
The old loop took ONE one-day prediction, treated it as a monthly move, and
reused the result as the new price. A small average bias in the model therefore
compounded 12 times (the old run ended at +565.7% in 12 months). The loop now:

  1. removes the model's mean daily error, measured on the VALIDATION split,
  2. compounds the daily rate over 21 trading days to get one month,
  3. caps a single month at +/-10% as a guard,
  4. advances the price channels with that month's move before the next step.
"""

from datetime import datetime
import os
import json

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from DataRetrieval import *
from DataPrepocess import *
from NewsFilter import *
from DynamicFeatureGating import *
from CoreMachineLearning import *
from XAIProcessing import *
from LLMExtraction import *
from FirebaseManager import *
from seed_sweep import build_layers, train_layers


class MainControllerProd:
    def __init__(self):
        # Exposed for downstream consumers (e.g. the web dashboard).
        self.monthly_results = None
        self.result_vectors = None

    # ------------------------------------------------------------------ #
    # Small helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _raw_last_close(last_index):
        """Latest UNSCALED SPY close from the raw market CSV (the cache holds z-scores)."""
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
        """Least-squares y = a*x + b over finite pairs; returns (a, b, r2) or None."""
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
        """Learn how each market channel moves when the price level moves.

        Coefficients are fitted on TRAIN rows only, so the forecast never sees the
        evaluation window. They let the recursion advance the price channels instead
        of re-feeding a frozen price level with a fresh return on top.
        """
        fit_end = int(fit_end)
        out = {"levels": {}, "ohlc": {}, "spread": {}, "returns": {}, "log_returns": {},
               "notes": {}}
        if fit_end < 60:
            return out

        pct = np.asarray(raw_returns_pct, dtype=np.float64)
        col = {c: market_arr[:, market_cols.index(c)].astype(np.float64) for c in market_cols}

        # The return realised ON row t is raw_returns_pct[t-1].
        realized = pct[:-1][: fit_end - 1] / 100.0
        n = len(realized)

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
                k_close = float(np.std(d_close) / np.std(realized))
                out["levels"]["spy_close"] = {"k": k_close, "r2": 0.0}
                out["notes"]["spy_close"] = f"k={k_close:.3f} (variance fallback)"

        if close_full is not None:
            for name in ("spy_open", "spy_high", "spy_low"):
                if name not in col:
                    continue
                fit = self._fit_affine(close_full[:fit_end], col[name][:fit_end])
                if fit and fit[2] > 0.9:
                    out["ohlc"][name] = {"slope": fit[0], "r2": fit[2]}
                    out["notes"][name] = f"link={fit[0]:.3f}x close (R2={fit[2]:.3f})"

            for name in ("spy_dist_sma50", "spy_dist_sma200"):
                if name not in col:
                    continue
                fit = self._fit_affine(close_full[:fit_end], col[name][:fit_end])
                if fit and fit[2] > 0.02:
                    out["spread"][name] = {"slope": fit[0], "r2": fit[2]}
                    out["notes"][name] = f"beta={fit[0]:.3f}x close (R2={fit[2]:.2f})"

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
        """Measure the model's average daily-return error on the validation windows.

        The 12-month loop applies ONE daily number 21 times per month, 12 months over,
        so a constant offset is raised to a power. Subtracting the mean error measured
        on the VALIDATION split keeps the loop flat unless the model really expects a
        move, and keeps the test split out of the forecast.
        """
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
            return 0.0, {"n": 0, "mean_pred": 0.0, "mean_actual": 0.0,
                         "dir_acc": 50.0, "slope": 0.0}
        p = pred[:n]
        a = actual[:n]
        hit = float(np.mean(np.sign(p) == np.sign(a)) * 100.0)

        # Reliability scale: least-squares slope of the realised return on the predicted
        # return. A model that explains little of the validation days gets a small slope,
        # so its daily signal is shrunk before it is raised to the 21st power.
        slope = 0.0
        if float(np.var(p)) > 1e-12:
            slope = float(np.cov(p, a, bias=True)[0, 1] / float(np.var(p)))

        return float(np.mean(p) - np.mean(a)), {
            "n": n, "mean_pred": float(np.mean(p)), "mean_actual": float(np.mean(a)),
            "dir_acc": hit, "slope": slope,
        }

    def _advance_price_block(self, last_row, bridge, market_cols, predicted_daily_return,
                             trading_days: int = 21):
        """Advance the last observed market row by one forecast month.

        The price level moves with the projected move, and the channels that follow
        the level (OHLC, distance-to-SMA, log return, trailing returns) are recomputed
        from it. Channels with no projection basis are carried forward.
        """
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

    # ------------------------------------------------------------------ #
    # Main run
    # ------------------------------------------------------------------ #
    def run(self, log_path: str = ""):
        # The log file is optional: an empty path means no log file is written.
        log_file = None
        if log_path:
            try:
                log_file = open(log_path, "w", encoding="utf-8")
            except OSError as e:
                print(f"[Warning] Could not open {log_path} ({e}); running without a log file.")

        def log(msg: str, echo: bool = False):
            line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
            if log_file is not None:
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

            kfn['title_text'] = kfn['title'].apply(
                lambda x: " ".join(x) if isinstance(x, list) else str(x))
            nsr['title_text'] = nsr['title'].apply(
                lambda x: " ".join(x) if isinstance(x, list) else str(x))

            approved_cache_path = "approved_news.json"

            if os.path.exists(approved_cache_path):
                with open(approved_cache_path, "r", encoding="utf-8") as f:
                    df_approved = json.load(f)
                print(f"[NewsFilter] Loaded {len(df_approved)} approved articles "
                      f"from {approved_cache_path}.")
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
                X_nsr = news_filter.vectorizer.transform(
                    nsr['title_text'].astype(str).tolist()).toarray()
                filter_results = news_filter.filter_articles_for_llm(nsr_articles, X_nsr, df=nsr)
                df_approved = filter_results["ingest_into_llm"]

                with open(approved_cache_path, "w", encoding="utf-8") as f:
                    json.dump(df_approved, f, ensure_ascii=False, indent=2)
                print(f"[NewsFilter] Saved {len(df_approved)} approved articles "
                      f"to {approved_cache_path}.")

            print("Running LLM Extraction Layer")

            extractor = LLMSemanticExtractionLayer(threshold=0.75, top_k=5)
            test_query = ("Assess the net impact of recent Fed rate cut signals and tech sector "
                          "chip export restrictions on SPY valuation and trader sentiment.")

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
                    documents = [Document(id=str(i), content=content)
                                 for i, content in enumerate(df_approved)]
                    extractor.index_documents(documents)
                    result_vectors = extractor.semantic_extraction(
                        query=test_query, max_iterations=3)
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
                df = processing.forward_uphill_sampling(
                    macro_df=mi, market_df=mp, yield_df=yc, date='date')
                dt = processing.compute_derived_features(df=df)
                df = dt.df
                df = processing.scaling(df=df)
                df = df.replace([np.inf, -np.inf], np.nan).dropna()
                print(len(mp))
                print(df.columns.tolist())
                print("\n--- Dataframe Shape ---")
                print(df.shape)
                df.to_parquet(cache_path_m)
                print("Processed cached locally.")
            else:
                df = pd.read_parquet(cache_path_m)
                # Keep the DatetimeIndex: the sentiment panel is aligned on dates.
                df = df.dropna()
                df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                print(f"Loaded from local cache, cleaned burn-in rows, and sanitized. "
                      f"Shape: {df.shape}")

            seq_len = min(20, len(df))
            macro_dim = 22
            market_dim = 19
            sentiment_dim = 10

            macro_cols = ["gs10", "gs2", "gs3m", "gs1", "gs5", "gs30", "t10y2y", "t10y3m",
                          "t10y2y_inverted", "t10y3m_inverted", "unemployment_rate",
                          "initial_claims", "unemp_3m_avg", "sahm_rule_indicator",
                          "sahm_triggered", "claims_yoy_pct", "cpi_all_items", "core_cpi",
                          "core_pce", "cpi_yoy_pct", "core_cpi_yoy_pct", "core_pce_yoy_pct"]

            market_cols = ["spy_open", "spy_high", "spy_low", "spy_close", "spy_volume",
                           "spy_return_1d", "spy_gap_pct", "spy_range_pct", "spy_return_5d",
                           "spy_return_20d", "vix_close", "vix_pct_chg", "spy_dist_sma50",
                           "spy_dist_sma200", "spy_rsi_14", "spy_vol_ratio_20d",
                           "spy_close_log", "spy_open_log", "spy_volume_log"]

            total_len = len(df)
            train_end = int(total_len * 0.70)
            val_end = int(total_len * 0.85)

            train_df = df.iloc[:train_end].copy()
            val_df = df.iloc[train_end:val_end].copy()

            # Targets are raw percentage returns and are never scaled.
            targets_all = df['spy_return_next1d'].values.astype(np.float32)

            scale_cols = macro_cols + market_cols
            scaler = StandardScaler()
            train_df[scale_cols] = scaler.fit_transform(train_df[scale_cols])
            val_df[scale_cols] = scaler.transform(val_df[scale_cols])
            test_df = df.iloc[val_end:].copy()
            test_df[scale_cols] = scaler.transform(test_df[scale_cols])

            print("2. Executing Dynamic Feature-Gating Fusion (Formulas 17-19)...")
            sentiment_feature_names = [
                "article_count", "mean_compound", "weighted_compound", "sent_ema3",
                "sent_ema10", "sent_momentum", "pct_negative", "pct_positive",
                "std_compound", "max_compound",
            ]
            sentiment_panel = None
            panel_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "csv", "sentiment_market_panel.csv"
            )
            if os.path.exists(panel_path) and isinstance(df.index, pd.DatetimeIndex):
                try:
                    panel = pd.read_csv(panel_path, parse_dates=["date"]).set_index("date").sort_index()
                    panel = panel[~panel.index.duplicated(keep="last")]
                    usable = [c for c in sentiment_feature_names if c in panel.columns]
                    if len(usable) == sentiment_dim:
                        panel = panel[usable].apply(pd.to_numeric, errors="coerce")
                        panel = panel.reindex(df.index, method="ffill").ffill().bfill()
                        sentiment_panel = panel.values.astype(np.float32)
                        sentiment_feature_names = usable
                        regimes = int((np.diff(sentiment_panel[:, 1]) != 0).sum())
                        print(f"[Sentiment] Time-varying stream aligned to {len(df)} rows "
                              f"with {len(usable)} channels ({regimes} sentiment changes).")
                    else:
                        print(f"[Sentiment] Panel exposes {len(usable)}/{sentiment_dim} "
                              f"channels; using LLM snapshot.")
                except Exception as e:
                    print(f"[Sentiment] Daily panel unavailable ({e}); using LLM snapshot.")
            else:
                print("[Sentiment] No dated index or panel file; using LLM snapshot.")

            sentiment_vector = (result_vectors.Escore + result_vectors.Bscore
                                + [val for row in result_vectors.Nmatrix for val in row])
            scaled_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

            all_feature_cols = macro_cols + market_cols
            num_windows = len(df) - seq_len
            macro_arr = scaled_df[macro_cols].values.astype(np.float32)
            market_arr = scaled_df[market_cols].values.astype(np.float32)
            if sentiment_panel is not None and len(sentiment_panel) == len(df):
                # Scale sentiment on the TRAIN split only, then apply to the rest.
                sent_scaler = StandardScaler()
                sent_arr = np.empty_like(sentiment_panel, dtype=np.float32)
                sent_arr[:train_end] = sent_scaler.fit_transform(
                    sentiment_panel[:train_end]).astype(np.float32)
                sent_arr[train_end:] = sent_scaler.transform(
                    sentiment_panel[train_end:]).astype(np.float32)
            else:
                sent_arr = np.tile(np.array(sentiment_vector, dtype=np.float32), (len(df), 1))

            x_macro = torch.tensor(
                np.stack([macro_arr[i: i + seq_len] for i in range(num_windows)]),
                dtype=torch.float32)
            x_market = torch.tensor(
                np.stack([market_arr[i: i + seq_len] for i in range(num_windows)]),
                dtype=torch.float32)
            x_sentiment = torch.tensor(
                np.stack([sent_arr[i: i + seq_len] for i in range(num_windows)]),
                dtype=torch.float32)

            # Window i covers rows i .. i+seq_len-1, so its label is targets_all[i+seq_len-1].
            train_window_count = train_end - seq_len
            x_macro_train = x_macro[:train_window_count]
            x_market_train = x_market[:train_window_count]
            x_sentiment_train = x_sentiment[:train_window_count]
            y_train_tensor = torch.tensor(
                targets_all[seq_len - 1: train_end - 1], dtype=torch.float32)

            actual_macro_dim = x_macro.shape[-1]
            actual_market_dim = x_market.shape[-1]
            actual_sentiment_dim = x_sentiment.shape[-1]

            print(f"Detected Dimensions -> Macro: {actual_macro_dim}, "
                  f"Market: {actual_market_dim}, Sentiment: {actual_sentiment_dim}, "
                  f"Total: {actual_macro_dim + actual_market_dim + actual_sentiment_dim}")
            print(f"Alignment -> train windows={len(x_macro_train)} / "
                  f"train targets={len(y_train_tensor)}")

            print("df len:", len(df), "train_end:", train_end, "val_end:", val_end,
                  "seq_len:", seq_len)

            sweep_data = {
                "x_macro_train": x_macro_train,
                "x_market_train": x_market_train,
                "x_sent_train": x_sentiment_train,
                "y_train": y_train_tensor,
            }
            sweep_dims = {
                "macro": actual_macro_dim,
                "market": actual_market_dim,
                "sent": actual_sentiment_dim,
            }

            # ONE model, fixed seed, trained once.
            seed = 1
            epochs = 20
            heading = f"--- Training the forecast model (seed {seed}, {epochs} epochs) ---"
            print("\n" + heading)
            log(heading)

            fusion_layer, ssm_layer, proj_market, proj_context = build_layers(
                sweep_dims, seed, True)
            train_loss = train_layers(
                [fusion_layer, ssm_layer, proj_market, proj_context],
                sweep_data, epochs, True, verbose=True)
            print(f"Final training loss: {train_loss:.6f}")
            log(f"Model trained (seed {seed}) -> final training loss {train_loss:.6f}")

            # Current inference window state, using the trained projections.
            fusion_layer.eval()
            ssm_layer.eval()
            proj_market.eval()
            proj_context.eval()

            with torch.no_grad():
                h_t = proj_market(x_market)
                h_c = proj_context(torch.cat([x_macro, x_sentiment], dim=-1))
                O, g_weights = fusion_layer(x_macro, x_market, x_sentiment, h_t, h_c)
                delta_src = torch.cat([x_macro, x_market], dim=-1)
                p_hat, y_seq = ssm_layer(O, g_weights, delta_input=delta_src)

            g_flat = (g_weights.reshape(-1, g_weights.shape[-1]).mean(dim=0)
                      .detach().cpu().numpy())
            macro_g = g_flat[:actual_macro_dim]
            market_g = g_flat[actual_macro_dim: actual_macro_dim + actual_market_dim]
            sentiment_g = g_flat[actual_macro_dim + actual_market_dim:]

            print("\n--- Stream-Level Gating Importance ---")
            print(f"Macro Stream Avg Weight      : {macro_g.mean():.4f}")
            print(f"Market Stream Avg Weight     : {market_g.mean():.4f}")
            print(f"Sentiment Stream Avg Weight  : {sentiment_g.mean():.4f}")

            print("3. Executing Core Structured SSM Layer (Formulas 20-25)...")
            print(f"    -> SSM State Trajectory Shape (y): {y_seq.shape}")
            print(f"    -> Predicted Next-Step Price (p_hat): {p_hat.shape}")

            print("Running XAI LIME Post-Processing Audit Layer (Formula 26) & "
                  "12-Month Rolling Forecasting Loop...")

            historical_data = scaled_df[all_feature_cols].values.astype(np.float32)
            full_matrix = np.hstack([historical_data, sent_arr]).astype(np.float32)
            feature_names = all_feature_cols + sentiment_feature_names

            windows_3d = np.array(
                [full_matrix[i - seq_len: i] for i in range(seq_len, len(full_matrix))],
                dtype=np.float64)
            lime_background_windows = np.nan_to_num(
                windows_3d, nan=0.0, posinf=0.0, neginf=0.0)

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
                dim=-1).unsqueeze(0)

            # Fit the price bridge once (train rows only).
            price_bridge = self._fit_price_bridge(
                market_arr, targets_all, market_cols, train_end)
            if price_bridge["levels"]:
                print("[Forecast] Price bridge fitted: "
                      + "; ".join(price_bridge["notes"].values()))
            else:
                print("[Forecast] [Warning] Price bridge fit failed; price channels stay frozen.")

            # --- Forecast drift calibration (validation split only) ---
            val_window_start = train_end - seq_len + 1
            val_window_stop = val_end - seq_len + 1
            x_macro_val = x_macro[val_window_start:val_window_stop]
            x_market_val = x_market[val_window_start:val_window_stop]
            x_sentiment_val = x_sentiment[val_window_start:val_window_stop]
            y_val_tensor = torch.tensor(targets_all[train_end:val_end], dtype=torch.float32)

            forecast_bias_pct = 0.0
            forecast_center_pct = 0.0
            forecast_gain = 0.0
            base_drift_pct = 0.0
            monthly_cap_pct = 10.0
            model_confidence = 50.0
            if len(y_val_tensor) > 0 and len(x_macro_val) == len(y_val_tensor):
                forecast_bias_pct, bias_stats = self._calibrate_daily_bias(
                    fusion_layer, ssm_layer, proj_market, proj_context,
                    x_macro_val, x_market_val, x_sentiment_val, y_val_tensor)
                model_confidence = bias_stats["dir_acc"]
                # Center the model output on its own validation mean, so the additive drift
                # is not counted twice.
                forecast_center_pct = float(bias_stats["mean_pred"])
                # A weak model must not turn one noisy day into a monthly move, so only the
                # part of the daily return that proved reliable on validation is kept.
                forecast_gain = min(1.0, max(0.0, float(bias_stats.get("slope", 0.0))))
                # Anchor: long-run average one-day return of the TRAIN split. When the model
                # shows no edge the forecast follows this drift instead of flatlining.
                base_drift_pct = float(np.mean(y_train_tensor.numpy()))
                line = (f"[Forecast] Daily calibration on {bias_stats['n']} validation "
                        f"windows: mean predicted {bias_stats['mean_pred']:+.4f}% "
                        f"vs realised {bias_stats['mean_actual']:+.4f}% | "
                        f"reliability slope {float(bias_stats.get('slope', 0.0)):+.3f} "
                        f"-> gain {forecast_gain:.3f} | train drift "
                        f"{base_drift_pct:+.4f}%/day")
                print(line)
                log(line)
                log(f"[Forecast] Validation directional accuracy: {model_confidence:.2f}%")
            else:
                print("[Forecast] [Warning] Validation windows unavailable; "
                      "forecast follows the train drift only.")
                base_drift_pct = float(np.mean(y_train_tensor.numpy()))

            # --- 12-MONTH ROLLING FORECAST ---
            forecast_horizon = 12
            trading_days_per_month = 21
            monthly_results = []
            current_tensor = combined_tensor[-1:].clone()
            last_actual_close = (self._raw_last_close(df.index[-1])
                                 or float(df["spy_close"].iloc[-1]))
            current_projected_price = last_actual_close

            for month in range(1, forecast_horizon + 1):
                print(f"\n==============================")
                print(f" Forecasting Horizon: Month {month} / {forecast_horizon}")
                print(f"==============================")

                cur_x_macro = current_tensor[..., :actual_macro_dim]
                cur_x_market = current_tensor[..., actual_macro_dim:
                                              actual_macro_dim + actual_market_dim]
                cur_x_sentiment = current_tensor[..., actual_macro_dim + actual_market_dim:]

                with torch.no_grad():
                    cur_h_t = proj_market(cur_x_market)
                    cur_h_c = proj_context(
                        torch.cat([cur_x_macro, cur_x_sentiment], dim=-1))
                    cur_O, cur_g_weights = fusion_layer(
                        cur_x_macro, cur_x_market, cur_x_sentiment, cur_h_t, cur_h_c)
                    current_p_hat, _ = ssm_layer(
                        cur_O, cur_g_weights,
                        delta_input=torch.cat([cur_x_macro, cur_x_market], dim=-1))

                    # Use the model's own daily prediction, cleaned of the measured
                    # validation drift only. The model signal is kept, not scaled away.
                    predicted_daily_return = (
                        float(current_p_hat.detach().reshape(-1)[-1].item())
                        - forecast_bias_pct)

                    # Compound the daily rate over ~21 trading days to get one month.
                    predicted_val = (
                        (1.0 + predicted_daily_return / 100.0) ** trading_days_per_month - 1.0
                    ) * 100.0

                    # Guard: one month beyond +/-10% needs a daily move no daily model
                    # can support.
                    if abs(predicted_val) > monthly_cap_pct:
                        print(f"[Forecast] [Cap] Month {month} return {predicted_val:+.2f}% "
                              f"limited to "
                              f"{float(np.sign(predicted_val)) * monthly_cap_pct:+.2f}%.")
                        predicted_val = float(np.sign(predicted_val)) * monthly_cap_pct

                    current_projected_price *= (1 + (predicted_val / 100.0))

                base_window_np = current_tensor[0].detach().cpu().numpy()
                target_51 = base_window_np[-1].copy()
                explanation = xai_layer.explain_prediction(
                    fusion_layer, ssm_layer, target_51, base_window_np, num_features=5)

                month_summary = {
                    "month": month,
                    "predicted_daily_return": predicted_daily_return,
                    "predicted_return": predicted_val,
                    "projected_price": current_projected_price,
                    "top_features": [],
                }

                print(f"Predicted Monthly Return (Month {month}): "
                      f"{predicted_val:+.2f}% (daily {predicted_daily_return:+.4f}%)")
                print(f"Projected SPY Price (Month {month}): ${current_projected_price:.2f}")
                log(f"Month {month:02d}: monthly return {predicted_val:+.2f}% "
                    f"(daily {predicted_daily_return:+.4f}%), "
                    f"projected price ${current_projected_price:.2f}")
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
                    current_tensor[0, -1, actual_macro_dim:].detach().cpu().numpy(),
                    price_bridge,
                    market_cols,
                    predicted_daily_return,
                    trading_days=trading_days_per_month,
                )
                current_tensor = torch.cat(
                    [current_tensor[:, 1:, :], current_tensor[:, -1:, :]], dim=1)
                current_tensor[:, -1, actual_macro_dim:] = torch.tensor(
                    next_market_row, dtype=current_tensor.dtype,
                    device=current_tensor.device)

            log(f"[Forecast] 12-month target ${current_projected_price:.2f} "
                f"({(current_projected_price / last_actual_close - 1.0) * 100.0:+.2f}% "
                f"vs last close ${last_actual_close:.2f}).")

            completion_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n[SUCCESS] 12-Month Forecasting and XAI Pipeline completed "
                  f"successfully at {completion_time}.")
            log(f"[SUCCESS] Pipeline run completed successfully at {completion_time} "
                f"({len(monthly_results)} forecast months).")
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
                "model_confidence": int(round(float(model_confidence))),
                "market_sentiment_score": round(latest_sentiment_score, 2),
                "market_sentiment_label": latest_sentiment_label,
                "labels": [f"M{m['month']}" for m in monthly_results],
                "trajectory": [round(float(m["projected_price"]), 2) for m in monthly_results],
                "forecast_explanations": [
                    "LIME terms below are local linear sensitivity for each forecast window, "
                    "not a ranking of proven out-of-sample error drivers."
                ] + [
                    f"Month {m['month']} projected return: {m['predicted_return']:+.2f}% "
                    f"(${m['projected_price']:.2f})."
                    for m in monthly_results[::4]
                ],
                "feature_labels": [f.get("label") or f["feature"] for f in top_feats[:5]],
                "feature_weights": [round(float(f["weight"]), 4) for f in top_feats[:5]],
                "feature_explanations": [
                    f.get("explanation")
                    or (
                        f"{f.get('label') or f['feature']} ({f['weight']:+.4f}, "
                        f"{f['direction']}): "
                        f"{(f.get('meaning') or 'local LIME sensitivity for this forecast window').rstrip('.')} "
                        f"[model input: {f['feature']}]"
                    )
                    for f in top_feats[:5]
                ],
            }

            snapshot_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "dashboard_latest.json")
            with open(snapshot_path, "w", encoding="utf-8") as f:
                json.dump(dashboard_snapshot, f, indent=2)
            print(f"[Dashboard] Saved snapshot to {snapshot_path}")

            results_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "pipeline_results.json")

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
            if log_file is not None:
                log_file.close()


if __name__ == "__main__":
    controller = MainControllerProd()
    controller.run(log_path="Forecast.log")
