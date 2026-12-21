# FINFORECAST AI

A context-aware hybrid forecasting system for SPY (S&P 500 ETF) next-day returns.

The system combines:

- **Numerical inputs**: 22 macroeconomic features and 19 market features.
- **Text inputs**: 10 sentiment features from a VADER daily panel and one LLM vector.
- **Dynamic Feature-Gating Fusion**: a learned gate that blends a market stream and a context stream.
- **Core model**: a Mamba state-space model (SSM) with a regression head.
- **XAI layer**: local LIME explanations for each forecast month.
- **Web dashboard**: a FastAPI and Jinja2 interface that shows the 12-month forecast and LIME feature weights.

## Results Summary

| Metric | Hybrid (30 runs, mean) | No-skill baseline (predict zero) |
|---|---|---|
| RMSE | 0.8744% | 0.7930% |
| MAE | 0.6923% | - |
| Directional Accuracy | 44.21% | - |

Single run (seed 31): RMSE 0.8563%, MAE 0.6404%, Directional Accuracy 51.94%.

The model does **not** beat a no-skill baseline on next-day SPY returns for this sample. See "Limitations".

## Project Structure

```
CP2/
|-- MainController.py          # Full pipeline: 30 runs, benchmarks, gating ablation, forecast
|-- MainControllerProd.py      # Single 12-month forecast run (writes Forecast.log)
|-- run_news_filter_kfn.py     # Benchmark script for LSTM, GRU, Transformer, Mamba, RF
|-- Maintest.py                # Statistics for the 30 runs (writes 30_run_stat.log)
|-- DataRetrieval.py           # Loads market, macro, yield, and news data
|-- DataPrepocess.py           # Text cleaning and numerical feature engineering
|-- NewsFilter.py              # TF-IDF + ensemble filter for approved news
|-- LLMExtraction.py           # LLM semantic extraction (Escore, Bscore, Nmatrix)
|-- FirebaseManager.py         # Firebase cache for the LLM vector
|-- DynamicFeatureGating.py    # Dynamic Feature-Gating Fusion layer
|-- CoreMachineLearning.py     # Mamba SSM, projections, regression head
|-- XAIProcessing.py           # LIME explanations
|-- Testing.py                 # Metrics, benchmarks, no-skill baselines
|-- seed_sweep.py              # Seed sweep and ablation training helpers
|-- csv/                       # Input datasets
|-- web_interface/             # FastAPI app, templates, static files
|-- pipeline_results.json      # Saved dashboard results (created by a run)
|-- Forecast.log               # Log of the latest production forecast
|-- output.log                 # Log of the full pipeline run
```

## Requirements

- Python 3.10 or later
- A CUDA-capable GPU is recommended for `mamba-ssm` and `causal-conv1d`

Install the listed packages:

```bash
pip install -r requirements.txt
```

`requirements.txt` was generated with `pipreqs` and lists the installed package versions. `uvicorn`, `jinja2`, `mamba-ssm`, and `causal-conv1d` are added by hand, because `pipreqs` does not detect them. `mamba-ssm` and `causal-conv1d` need a CUDA-capable GPU and a matching CUDA toolkit to build.

## Data

The input CSV files are in `csv/`:

- `market_prices.csv` - SPY OHLC, volume, VIX
- `macro_indicators.csv` - interest rates, unemployment, inflation
- `yield_curve.csv` - Treasury yields
- `credit_spreads.csv` - credit spreads
- `kaggle_fake_news_FULL.csv` - labeled news for the credibility filter
- `news_sentiment_raw.csv`, `news_sentiment_daily.csv` - news sentiment data
- `sentiment_market_panel.csv` - VADER daily panel (10 channels)
- `llm_sentiment_daily.csv` - LLM sentiment data
- `ml_features.csv` - processed features

Note: `DataRetrieval.py` has local absolute paths. Change these paths to your own folder before you run the pipeline.

## Configuration

Set these environment variables before you run the code:

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Google AI Studio key for `LLMExtraction.py` |

For Firebase, place your own `serviceAccountKey.json` in the project root. The file is not in this repository. If the file is missing, `FirebaseManager.py` prints a warning and runs in offline mode.

Do not commit `serviceAccountKey.json` or `.env`. Add them to `.gitignore`.

## How to Run

### Full pipeline (30 runs, benchmarks, gating ablation, forecast)

```bash
python MainController.py
```

This run is long. It writes the pipeline log, `pipeline_results.json`, and `dashboard_latest.json`. To log the console output to `output.log`, run `run_main.bat` instead. Update the paths in `run_main.bat` first.

### Production 12-month forecast

```bash
python MainControllerProd.py
```

This run writes `Forecast.log` and `pipeline_results.json`.

The forecast loop does 12 monthly steps. Each step predicts a next-day return in percent. The return is compounded over 21 trading days with `(1 + r/100)^21 - 1` and capped at ±10% per month. The model is not called recursively 252 times.

### Benchmarks

```bash
python run_news_filter_kfn.py
```

This run trains and scores LSTM, GRU, Vanilla Transformer (with and without Dynamic Feature Gating), a standalone Mamba model, and Random Forest.

### 30-run statistics

```bash
python Maintest.py
```

This run reads `output.log` and writes `30_run_stat.log`.

### Web dashboard

```bash
uvicorn web_interface.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser.

- The backend loads saved results from `pipeline_results.json`.
- The **Predict** button starts a full pipeline run in a background thread.
- The 3M / 6M / 12M selector changes only the chart view.
- The feature-importance page shows local LIME weights for each forecast month.

## Method Summary

1. **News filter**: TF-IDF features and a weighted ensemble remove low-credibility articles.
2. **LLM extraction**: extracts `Escore` [fear, greed, panic], `Bscore` [buying, selling, holding], and `Nmatrix` (2x2). The result is cached in Firebase.
3. **Sentiment stream**: the LLM vector fills the first 7 days. The VADER daily panel fills the rest, because the article count is small compared with the date range.
4. **Feature gating**: an MLP computes a gate `g` per day. The fused vector is `O = g * h_t + (1 - g) * h_c + Z`. The gate scales the SSM input.
5. **SSM forecast**: the Mamba SSM predicts the next-day return in percent.
6. **XAI**: LIME explains one input window (20 days x 51 features) per forecast month.

## Evaluation

- **Metrics**: MAE (primary), RMSE (secondary), Directional Accuracy (secondary).
- **No-skill baseline**: predict zero change (RMSE 0.7930%) or predict the train mean (RMSE 0.7989%).
- **Ablations**: sentiment on/off; learned gate vs. fixed gate (0.5) vs. no fusion.
- **Seeds**: 30 independent runs for the main result. Benchmark and ablation runs use one fixed seed.

## Limitations

- The model has no useful skill for next-day SPY returns on this small sample (584 train, 129 test windows).
- The LLM vector is a single fixed snapshot, not a per-month extraction. The API quota ran out before per-month extraction.
- The XAI audit verdict is **not supported**. LIME fits the model well (mean surrogate R2 = 0.9205), but removing the top LIME features lowers Directional Accuracy from 51.94% to 44.96%. The explanations show how the model behaves, not why the market moves.
- The gate ablation shows that no fusion has lower RMSE than the learned gate. The learned gate does not improve RMSE on this sample.
- The standalone Mamba benchmark is an outlier because of its training setup (3 epochs with a full batch and input normalization). It is not a fair test of the Mamba family.

## Security

- Never commit `serviceAccountKey.json`, `.env`, or API keys.
- If a key leaks, rotate it in the provider console.
