import numpy as np
import torch
from lime.lime_tabular import LimeTabularExplainer


FEATURE_MAP = {
            # --- Market Prices & Technicals (market_prices.csv) ---
            "spy_open": {
            "label": "SPY opening price",
            "group": "price action",
            "meaning": "price at which SPY started trading for the session, adjusted for splits and dividends",
            },
            "spy_high": {
                "label": "SPY intraday high",
                "group": "price action",
                "meaning": "highest price SPY reached during the trading session, adjusted for splits and dividends",
            },
            "spy_low": {
                "label": "SPY intraday low",
                "group": "price action",
                "meaning": "lowest price SPY dropped to during the trading session, adjusted for splits and dividends",
            },
            "spy_close": {
                "label": "SPY closing price",
                "group": "price action",
                "meaning": "final price of SPY at the end of the trading session, adjusted for splits and dividends",
            },
            "spy_volume": {
                "label": "SPY trading volume",
                "group": "liquidity",
                "meaning": "total number of shares traded that day; higher numbers mean more active trading",
            },
            "spy_return_1d": {
                "label": "1-day SPY return",
                "group": "short-term return",
                "meaning": "percentage gain or loss over one trading day; positive means the price went up, negative means it went down",
            },
            "spy_gap_pct": {
                "label": "overnight gap (%)",
                "group": "price action",
                "meaning": "percentage jump or drop between the prior close and today's open; positive is a gap up, negative is a gap down",
            },
            "spy_range_pct": {
                "label": "intraday trading range (%)",
                "group": "intraday volatility",
                "meaning": "size of the price swing during the day compared with the previous close; larger values mean bigger daily swings",
            },
            "spy_return_5d": {
                "label": "5-day rolling return",
                "group": "short-term momentum",
                "meaning": "percentage gain or loss over the past 5 trading days, showing roughly a week of price direction",
            },
            "spy_return_20d": {
                "label": "20-day rolling return",
                "group": "medium-term momentum",
                "meaning": "percentage gain or loss over the past 20 trading days, showing roughly a month of price direction",
            },
            "vix_close": {
                "label": "market fear gauge (VIX) level",
                "group": "implied volatility",
                "meaning": "market volatility gauge at the close; higher values mean traders expect bigger price swings and feel more cautious",
            },
            "vix_pct_chg": {
                "label": "daily change in market fear gauge (%)",
                "group": "implied volatility",
                "meaning": "daily percentage change in expected market swings; positive means rising nervousness, negative means calmer markets",
            },
            "market_direction": {
                "label": "market direction regime",
                "group": "market direction",
                "meaning": "market's daily direction: +1 on an up day, -1 on a down day, and 0 on a flat day, based on broad stock movement",
            },
            "spy_dist_sma50": {
                "label": "distance from 50-day average (%)",
                "group": "medium-term trend",
                "meaning": "distance of SPY above (>0) or below (<0) its 50-day average price, in percent",
            },
            "spy_dist_sma200": {
                "label": "distance from 200-day average (%)",
                "group": "long-term trend",
                "meaning": "distance of SPY above (>0) or below (<0) its 200-day average price, in percent",
            },
            "spy_rsi_14": {
                "label": "recent price strength (0-100)",
                "group": "momentum oscillator",
                "meaning": "0–100 measure of recent gains vs. losses over 14 days; above 70 means rapid recent gains, below 30 means heavy recent drops",
            },
            "spy_vol_ratio_20d": {
                "label": "20-day trading activity ratio",
                "group": "liquidity",
                "meaning": "share volume compared with its 20-day average; above 1 means busier trading than usual, below 1 means quieter trading",
            },

            # --- Yield Curve & Interest Rates (yield_curve.csv) ---
            "gs10": {
                "label": "10-year government borrowing rate (%)",
                "group": "interest rates",
                "meaning": "typical interest rate on 10-year government bonds, reflecting long-term borrowing and growth/inflation expectations",
            },
            "gs2": {
                "label": "2-year government borrowing rate (%)",
                "group": "interest rates",
                "meaning": "typical interest rate on 2-year government bonds, closely tied to near-term interest rate expectations",
            },
            "gs3m": {
                "label": "3-month government borrowing rate (%)",
                "group": "interest rates",
                "meaning": "typical interest rate on 3-month government bills, closely tracking very short-term borrowing and policy rates",
            },
            "gs1": {
                "label": "1-year government borrowing rate (%)",
                "group": "interest rates",
                "meaning": "1-year government bond interest rate, showing where interest rates are expected to be a year from now",
            },
            "gs5": {
                "label": "5-year government borrowing rate (%)",
                "group": "interest rates",
                "meaning": "5-year government bond interest rate, showing interest rate expectations over the next few years",
            },
            "gs30": {
                "label": "30-year government borrowing rate (%)",
                "group": "interest rates",
                "meaning": "typical interest rate on 30-year government bonds, reflecting long-term borrowing expectations",
            },
            "t10y2y": {
                "label": "10Y–2Y yield spread (pp)",
                "group": "yield curve",
                "meaning": "gap between 10-year and 2-year interest rates; below 0 means longer-term rates are lower",
            },
            "t10y3m": {
                "label": "10Y–3M yield spread (pp)",
                "group": "yield curve",
                "meaning": "gap between 10-year and 3-month interest rates; below 0 means longer-term rates are lower",
            },
            "t10y2y_inverted": {
                "label": "10Y–2Y inversion indicator",
                "group": "yield curve",
                "meaning": "flag for whether 10-year interest rates sit below 2-year rates (1 = yes, 0 = no)",
            },
            "t10y3m_inverted": {
                "label": "10Y–3M inversion indicator",
                "group": "yield curve",
                "meaning": "flag for whether 10-year interest rates sit below 3-month rates (1 = yes, 0 = no)",
            },

            # --- Unemployment & Labor Market (macro_indicators.csv) ---
            "unemployment_rate": {
                "label": "civilian unemployment rate (%)",
                "group": "labor market",
                "meaning": "seasonally adjusted civilian unemployment rate; higher values signal looser labor conditions",
            },
            "initial_claims": {
                "label": "initial jobless claims",
                "group": "labor market",
                "meaning": "monthly average of weekly initial unemployment claims; rises indicate weakening labor demand",
            },
            "unemp_3m_avg": {
                "label": "3-month average unemployment (%)",
                "group": "labor market",
                "meaning": "average unemployment rate over the past three months to smooth out single-month bumps",
            },
            "sahm_rule_indicator": {
                "label": "job-market recession warning level",
                "group": "recession / labor",
                "meaning": "climb in recent unemployment above its recent low; 0.50 or higher is a warning sign",
            },
            "sahm_triggered": {
                "label": "recession warning triggered (yes/no)",
                "group": "recession / labor",
                "meaning": "flag for whether a sharp jump in unemployment passed its recession warning line (1 = yes, 0 = no)",
            },
            "claims_yoy_pct": {
                "label": "YoY initial claims change (%)",
                "group": "labor market",
                "meaning": "year-over-year percentage change in initial jobless claims",
            },

            # --- Inflation (macro_indicators.csv) ---
            "cpi_all_items": {
                "label": "CPI (all items index)",
                "group": "inflation",
                "meaning": "everyday consumer price level for all urban consumers across all items",
            },
            "core_cpi": {
                "label": "Core CPI index",
                "group": "inflation",
                "meaning": "everyday consumer price level, excluding food and energy",
            },
            "core_pce": {
                "label": "core everyday spending price level",
                "group": "inflation",
                "meaning": "measure of how much everyday household spending prices change",
            },
            "cpi_yoy_pct": {
                "label": "YoY CPI inflation (%)",
                "group": "inflation",
                "meaning": "yearly percentage change in everyday consumer prices",
            },
            "core_cpi_yoy_pct": {
                "label": "YoY Core CPI inflation (%)",
                "group": "inflation",
                "meaning": "year-over-year percentage change in inflation",
            },
            "core_pce_yoy_pct": {
                "label": "YoY Core PCE inflation (%)",
                "group": "inflation",
                "meaning": "year-over-year percentage change in consumption expenditures",
            },

            # --- Semantic Features ---
            # --- Log-scaled price/liquidity channels (same data, compressed scale) ---
            "spy_close_log": {
                "label": "SPY closing price (log scale)",
                "group": "price action",
                "meaning": "the closing price on a compressed scale, so a 1% move looks the same whether SPY is cheap or expensive",
            },
            "spy_open_log": {
                "label": "SPY opening price (log scale)",
                "group": "price action",
                "meaning": "the opening price on a compressed scale, used the same way as the closing price version",
            },
            "spy_volume_log": {
                "label": "SPY trading volume (log scale)",
                "group": "liquidity",
                "meaning": "shares traded that day on a compressed scale, so a few extremely busy days do not drown out normal ones",
            },

            # --- Daily news-sentiment panel (sentiment_market_panel.csv) ---
            "article_count": {
                "label": "number of news articles",
                "group": "news volume",
                "meaning": "number of market news stories published that day; more stories means more attention on the market",
            },
            "mean_compound": {
                "label": "average news tone",
                "group": "news tone",
                "meaning": "average sentiment of the day's articles, from -1 (very negative) to +1 (very positive)",
            },
            "weighted_compound": {
                "label": "news tone, weighted by article influence",
                "group": "news tone",
                "meaning": "average news sentiment where more influential articles count for more",
            },
            "sent_ema3": {
                "label": "news tone, 3-day average",
                "group": "news tone",
                "meaning": "a smoothed version of daily news sentiment that reacts quickly to new stories",
            },
            "sent_ema10": {
                "label": "news tone, 10-day average",
                "group": "news tone",
                "meaning": "a slower-smoothed version of news sentiment showing the mood over about two weeks",
            },
            "sent_momentum": {
                "label": "change in news tone",
                "group": "news tone",
                "meaning": "direction of the news mood compared with the days before, improving or getting worse",
            },
            "pct_negative": {
                "label": "share of negative articles (%)",
                "group": "news tone",
                "meaning": "percentage of that day's articles that read as negative",
            },
            "pct_positive": {
                "label": "share of positive articles (%)",
                "group": "news tone",
                "meaning": "percentage of that day's articles that read as positive",
            },
            "std_compound": {
                "label": "spread of news opinion",
                "group": "news tone",
                "meaning": "amount of disagreement among the day's articles; high values mean mixed, confusing news",
            },
            "max_compound": {
                "label": "most positive article score",
                "group": "news tone",
                "meaning": "sentiment score of the single most positive article that day",
            },

            # --- LLM sentiment snapshot (used when the daily panel is unavailable) ---
            "escore_fear": {
                "label": "fear sentiment score",
                "group": "market sentiment",
                "meaning": "0.0 to 1.0 score showing how strongly fear or worry appears in market text; higher means more fear",
            },
            "escore_greed": {
                "label": "greed sentiment score",
                "group": "market sentiment",
                "meaning": "0.0 to 1.0 score showing how strongly optimism or greed appears in market text; higher means more greed",
            },
            "escore_panic": {
                "label": "panic sentiment score",
                "group": "market sentiment",
                "meaning": "0.0 to 1.0 score showing how strongly alarm or panic appears in market text; higher means stronger panic signals",
            },
            "bscore_buying_trend": {
                "label": "buying trend score",
                "group": "behavioural trend",
                "meaning": "strength of buying interest mentioned or implied in market signals; higher means stronger buying lean",
            },
            "bscore_selling_trend": {
                "label": "selling trend score",
                "group": "behavioural trend",
                "meaning": "strength of selling pressure mentioned or implied in market signals; higher means stronger selling lean",
            },
            "bscore_holding_trend": {
                "label": "holding trend score",
                "group": "behavioural trend",
                "meaning": "strength of staying put or holding positions in market signals; higher means more wait-and-see behaviour",
            },
            "nmatrix_0_0": {
                "label": "market condition cell (row 1, col 1)",
                "group": "market condition",
                "meaning": "first value in the 2x2 summary grid of numeric market condition signals",
            },
            "nmatrix_0_1": {
                "label": "market condition cell (row 1, col 2)",
                "group": "market condition",
                "meaning": "second value in the 2x2 summary grid of numeric market condition signals",
            },
            "nmatrix_1_0": {
                "label": "market condition cell (row 2, col 1)",
                "group": "market condition",
                "meaning": "third value in the 2x2 summary grid of numeric market condition signals",
            },
            "nmatrix_1_1": {
                "label": "market condition cell (row 2, col 2)",
                "group": "market condition",
                "meaning": "fourth value in the 2x2 summary grid of numeric market condition signals",
            },
        }


# One plain-English sentence for every channel. The template holds the fixed words;
# render_explanation() fills the slots, so the LIME number reads inside the sentence
# instead of sitting in a bracket at the front. Add "sentence" to a single FEATURE_MAP
# entry to change only that channel; every other channel keeps this shared pattern.
SENTENCE_TEMPLATE = (
    "The {label} channel pushes the month-{month} forecast {trend} by {magnitude}. "
    "It reflects the {meaning}."
)


def render_explanation(info: dict, weight: float, month: int) -> str:
    """Fill a FEATURE_MAP sentence template with one LIME weight and forecast month."""
    template = info.get("sentence") or SENTENCE_TEMPLATE
    w = float(weight)
    meaning = str(info.get("meaning", "")).strip().rstrip(".")
    if meaning.startswith("the "):
        meaning = meaning[4:]
    text = template.format(
        label=info.get("label", "model input"),
        value=f"{w:+.3f}",
        magnitude=f"{abs(w):.3f}",
        month=int(month),
        trend="down" if w < 0 else "up",
        meaning=meaning,
    )
    return text if text.endswith(".") else text + "."


def describe_feature(name: str) -> dict:
    """Plain-English label, group and explanation for one model input channel.

    A name that is not in FEATURE_MAP still gets a readable fallback rather than the
    bare column name, so an unmapped channel can never leak `gs5` or `bscore_...` into
    a user-facing explanation.
    """
    key = str(name).strip()
    info = FEATURE_MAP.get(key)
    if info is None:
        return {
            "feature": key,
            "label": key.replace("_", " "),
            "group": "model input",
            "meaning": "a raw model input that has no plain-language description yet",
        }
    return {
        "feature": key,
        "label": info["label"],
        "group": info["group"],
        "meaning": info["meaning"],
    }


class WindowExplanation:
    """LIME output for one window, aggregated to per-channel terms."""

    def __init__(self, signed, influence, per_step, num_features, lime_exp):
        self._signed = signed            # [(name, sum_t w_t)] sorted by |sum|
        self._influence = influence      # [(name, mean_t |w_t|)] sorted descending
        self._per_step = per_step        # [((t, name), w)] ordered by t
        self.num_features = int(num_features)
        self._lime = lime_exp

    def as_list(self, num_features=None):
        """Top channels by absolute signed contribution (what the UI displays)."""
        n = self.num_features if num_features is None else int(num_features)
        return [(name, weight) for name, weight in self._signed[:max(1, n)]]

    def as_labelled_list(self, num_features=None):
        """Top channels as (plain-English channel info, weight) pairs.

        The raw column name stays available under info["feature"], so a caller can
        still match it against the model's inputs while showing the readable label.
        """
        return [
            (describe_feature(name), float(weight))
            for name, weight in self.as_list(num_features)
        ]

    def as_map(self):
        return dict(self._signed)

    def as_ranking(self):
        """All channels ranked by mean absolute per-step weight."""
        return list(self._influence)

    def as_window_list(self):
        return list(self._per_step)

    @property
    def local_pred(self):
        try:
            return float(np.asarray(self._lime.local_pred).reshape(-1)[0])
        except Exception:
            return None

    @property
    def score(self):
        try:
            return float(self._lime.score)
        except Exception:
            return None


class XAIProcessing:
    def __init__(self, training_data: np.ndarray, feature_names: list,
                 proj_market: torch.nn.Module = None, proj_context: torch.nn.Module = None,
                 macro_dim: int = 22, market_dim: int = 19, seq_length: int = 20,
                 random_state: int = 42):

        self.feature_names = list(feature_names)
        self.proj_market = proj_market
        self.proj_context = proj_context
        self.macro_dim = int(macro_dim)
        self.market_dim = int(market_dim)
        self.seq_length = int(seq_length)
        self._seed = int(random_state)

        n_features = len(self.feature_names)
        background = np.asarray(training_data, dtype=np.float64)


        # Accept either real windows [N, seq, F] or an already-flattened [N, seq * F].
        # A plain [N, F] block of single rows is tiled into constant windows so callers
        # that only hold last-row samples still get a usable perturbation scale.
        if background.ndim == 3:
            background = background[:, -self.seq_length:, :].reshape(background.shape[0], -1)
        elif background.ndim == 2 and background.shape[1] == self.seq_length * n_features:
            pass
        else:
            rows = background.reshape(background.shape[0], -1)
            background = np.repeat(rows[:, None, :], self.seq_length, axis=1).reshape(
                rows.shape[0], -1
            )

        background = np.nan_to_num(background, nan=0.0, posinf=0.0, neginf=0.0)

        # LIME scales each column's perturbations from this background. Columns that are
        # constant across history (the sentiment channels often are) would otherwise have
        # zero spread, so they get a tiny jitter instead of a degenerate scale.
        std = background.std(axis=0)
        flat_cols = np.where(std < 1e-3)[0]
        if flat_cols.size:
            rng = np.random.default_rng(self._seed)
            background[:, flat_cols] += rng.normal(
                0.0, 0.01, size=(background.shape[0], flat_cols.size)
            )

        self.background_rows = int(background.shape[0])
        self.window_feature_names = [
            f"t{t}_{name}" for t in range(self.seq_length) for name in self.feature_names
        ]

        # `sample_around_instance=True` keeps neighbour distances at the normal
        # ~sqrt(2 * n_inputs) scale. With the default (background-mean) sampling, constant
        # columns put the explained row hundreds of units away, every kernel weight
        # underflowed to zero and the Ridge fit collapsed to the intercept.
        self.explainer = LimeTabularExplainer(
            training_data=background,
            feature_names=self.window_feature_names,
            class_names=['predicted_trend'],
            mode='regression',
            discretize_continuous=False,
            sample_around_instance=True,
            random_state=self._seed,
        )

    # ------------------------------------------------------------------
    def _aggregate(self, exp, num_features):
        buckets = {name: [] for name in self.feature_names}
        per_step = []
        for label, weight in exp.as_list():
            head, sep, tail = str(label).partition("_")
            if not sep or not head.startswith("t"):
                continue
            try:
                step = int(head[1:])
            except ValueError:
                continue
            if tail not in buckets:
                continue
            w = float(weight)
            buckets[tail].append(w)
            per_step.append(((step, tail), w))

        signed, influence = [], []
        for name, weights in buckets.items():
            if weights:
                arr = np.asarray(weights, dtype=np.float64)
                signed.append((name, float(arr.sum())))
                influence.append((name, float(np.abs(arr).mean())))
            else:
                signed.append((name, 0.0))
                influence.append((name, 0.0))

        signed.sort(key=lambda kv: abs(kv[1]), reverse=True)
        influence.sort(key=lambda kv: kv[1], reverse=True)
        per_step.sort(key=lambda kv: kv[0])
        return WindowExplanation(signed, influence, per_step, num_features, exp)

    # ------------------------------------------------------------------
    def explain_prediction(
        self,
        fusion_module: torch.nn.Module,
        ssm_module: torch.nn.Module,
        target_51=None,
        base_window_51=None,
        seq_length: int = None,
        num_features: int = 10,
        num_samples: int = 1500,
        feature_selection: str = "highest_weights",
    ):
        """Explain the whole `base_window` window, returning per-channel terms.

        `target_51` is accepted for call compatibility (the newest row of the window)
        and is not used on its own: the window is explained in full.
        """
        fusion_module.eval()
        ssm_module.eval()
        device = next(fusion_module.parameters()).device

        seq_len = int(seq_length) if seq_length else self.seq_length
        n_features = len(self.feature_names)

        if base_window_51 is None:
            base_window_51 = target_51
        base_win = np.asarray(base_window_51, dtype=np.float32)
        base_win = np.nan_to_num(base_win, nan=0.0, posinf=0.0, neginf=0.0)
        if base_win.ndim == 1:
            base_win = base_win.reshape(-1, n_features)
        base_win = base_win[-seq_len:, :]
        if base_win.shape[0] < seq_len:
            # A bare last row is all we were given: hold it constant over the window.
            base_win = np.repeat(base_win[-1:], seq_len, axis=0)
        flat_row = base_win.reshape(-1).astype(np.float64)

        dim_macro = self.macro_dim
        dim_market = self.market_dim

        def model_predict_wrapper(perturbed_flat: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                batch_size = perturbed_flat.shape[0]
                batch_windows = perturbed_flat.reshape(batch_size, seq_len, n_features)
                tensor_inputs = torch.tensor(
                    batch_windows.astype(np.float32), dtype=torch.float32, device=device
                )

                x_macro = tensor_inputs[:, :, :dim_macro]
                x_market = tensor_inputs[
                    :, :, dim_macro : dim_macro + dim_market
                ]
                x_sentiment = tensor_inputs[:, :, dim_macro + dim_market :]
                if x_sentiment.shape[-1] == 0:
                    x_sentiment = None

                if self.proj_market is not None and self.proj_context is not None:
                    h_t = self.proj_market(x_market)
                    h_c = self.proj_context(
                        torch.cat([x_macro, x_sentiment], dim=-1)
                        if x_sentiment is not None
                        else x_macro
                    )
                else:
                    h_t = torch.zeros_like(tensor_inputs)
                    h_c = torch.zeros_like(tensor_inputs)

                O, g_weights = fusion_module(
                    x_macro, x_market, x_sentiment, h_t, h_c
                )
                p_hat, _ = ssm_module(O, g_weights)

                return p_hat.detach().cpu().numpy().reshape(batch_size, -1)[:, -1]

        # Deterministic surrogate: the explainer holds a RandomState that advances between
        # calls, so re-seeding here keeps repeated explanations of the same window identical.
        self.explainer.random_state = np.random.RandomState(self._seed)

        n_inputs = seq_len * n_features
        kwargs = dict(
            data_row=flat_row,
            predict_fn=model_predict_wrapper,
            num_features=n_inputs,
            num_samples=int(num_samples),
        )
        try:
            exp = self.explainer.explain_instance(
                feature_selection=feature_selection, **kwargs
            )
        except TypeError:
            # Older lime builds without the feature_selection kwarg.
            exp = self.explainer.explain_instance(**kwargs)

        return self._aggregate(exp, num_features)
