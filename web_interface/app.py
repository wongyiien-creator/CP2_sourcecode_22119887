import asyncio
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


RESULTS_CACHE = PROJECT_ROOT / "pipeline_results.json"

app = FastAPI(title="FINFORECAST AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class MonthFeatureBundle(BaseModel):
    month: int
    feature_labels: List[str]
    feature_weights: List[float]
    feature_explanations: List[str]

class ForecastResponse(BaseModel):
    ticker: str
    region: str
    date_range: str
    selected_month: int
    predicted_target: float
    predicted_growth_pct: float
    current_price: float
    last_month_change_pct: float
    market_mood: str
    investor_action: str
    market_sentiment_score: float
    market_sentiment_label: str
    labels: List[str]
    trajectory: List[float]
    forecast_explanations: List[str]
    feature_labels: List[str]
    feature_weights: List[float]
    feature_explanations: List[str]


_pipeline_output: Dict[str, Any] | None = None
_pipeline_mtime: float | None = None
_pipeline_lock = threading.Lock()

# State of the dashboard's "Predict" button, which re-runs the whole pipeline.
JOB: Dict[str, Any] = {
    "status": "idle", 
    "started_at": None,
    "finished_at": None,
    "generated_at": None,
    "error": None,
}
_job_lock = threading.Lock()


def _normalise_monthly_results(monthly_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cast the pipeline's numpy scalars to plain Python types so they serialise to JSON."""
    normalised = []
    for month in monthly_results:
        normalised.append(
            {
                "month": int(month["month"]),
                "predicted_return": float(month["predicted_return"]),
                "projected_price": float(month["projected_price"]),
                "top_features": [
                    {
                        "feature": str(feature["feature"]),
                        "label": str(feature.get("label") or feature["feature"]),
                        "group": str(feature.get("group") or ""),
                        "meaning": str(feature.get("meaning") or ""),
                        "weight": float(feature["weight"]),
                        "direction": str(feature["direction"]),
                    }
                    for feature in month.get("top_features", [])
                ],
            }
        )
    return normalised


def _run_pipeline_and_cache() -> Dict[str, Any]:
    """Run the whole FINFORECAST pipeline once and rewrite the dashboard cache."""
    global _pipeline_output, _pipeline_mtime

    from Forecast import Forecast  # heavy import, kept out of startup

    previous_cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        controller = Forecast()
        monthly_results = controller.run(log_path="Forecast.log")
        result_vectors = controller.result_vectors
    finally:
        os.chdir(previous_cwd)

    payload = {
        "monthly_results": _normalise_monthly_results(monthly_results),
        "sentiment": {
            "escore": [float(value) for value in (result_vectors.Escore or [])],
            "bscore": [float(value) for value in (result_vectors.Bscore or [])],
        },
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(RESULTS_CACHE, "w", encoding="utf-8") as cache_file:
        json.dump(payload, cache_file, indent=2)

    with _pipeline_lock:
        _pipeline_output = payload
        _pipeline_mtime = RESULTS_CACHE.stat().st_mtime

    print(
        f"[Dashboard] Pipeline run completed at {payload['generated_at']}: "
        f"{len(payload['monthly_results'])} months cached to {RESULTS_CACHE.name}",
        flush=True,
    )
    return payload


def load_pipeline_output() -> Dict[str, Any]:
    """Newest pipeline results: the forecast pipeline rewrites the cache on every run."""
    global _pipeline_output, _pipeline_mtime

    if RESULTS_CACHE.exists():
        mtime = RESULTS_CACHE.stat().st_mtime
        if _pipeline_output is not None and mtime == _pipeline_mtime:
            return _pipeline_output

        with _pipeline_lock:
            mtime = RESULTS_CACHE.stat().st_mtime
            if _pipeline_output is None or mtime != _pipeline_mtime:
                with open(RESULTS_CACHE, "r", encoding="utf-8") as cache_file:
                    _pipeline_output = json.load(cache_file)
                _pipeline_mtime = mtime
                print(
                    f"[Dashboard] Loaded pipeline results: "
                    f"{len(_pipeline_output.get('monthly_results', []))} months, "
                    f"generated {_pipeline_output.get('generated_at', 'unknown')}",
                    flush=True,
                )
        return _pipeline_output

    return _run_pipeline_and_cache()


def start_prediction_refresh() -> Dict[str, Any]:
    """Kick off a full pipeline run in a worker thread unless one is already running."""
    with _job_lock:
        if JOB["status"] == "running":
            return dict(JOB)
        JOB.update(
            status="running",
            started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            finished_at=None,
            generated_at=None,
            error=None,
        )

    def _worker() -> None:
        try:
            payload = _run_pipeline_and_cache()
        except Exception as exc:  # surface the failure to the dashboard client
            with _job_lock:
                JOB.update(
                    status="failed",
                    finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    error=f"{type(exc).__name__}: {exc}",
                )
            print(
                f"[Dashboard] Prediction refresh failed: {type(exc).__name__}: {exc}",
                flush=True,
            )
            return

        with _job_lock:
            JOB.update(
                status="completed",
                finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                generated_at=payload.get("generated_at"),
            )
        print(f"[Dashboard] Prediction refresh completed at {JOB['generated_at']}.", flush=True)

    threading.Thread(target=_worker, name="pipeline-refresh", daemon=True).start()
    return dict(JOB)


def sentiment_from_vectors(escore: List[float], bscore: List[float]) -> tuple[float, str]:
    """Collapse Escore [fear, greed, panic] and Bscore [buying, selling, holding] into one score."""
    if len(escore) < 3 or len(bscore) < 2:
        return 0.0, "Neutral"

    bullish = (float(escore[1]) + float(bscore[0])) / 2.0
    bearish = (float(escore[0]) + float(escore[2]) + float(bscore[1])) / 3.0
    score = max(-1.0, min(1.0, bullish - bearish))

    if score > 0.1:
        label = "Bullish"
    elif score < -0.1:
        label = "Bearish"
    else:
        label = "Neutral"

    return score, label


def dominant_emotion(escore: List[float]) -> str:
    """Pick the dominant market emotion from the Escore [fear, greed, panic]."""
    if not escore or len(escore) < 3:
        return "Neutral"
    labels = ["Fear", "Greed", "Panic"]
    idx = max(range(len(escore)), key=lambda i: float(escore[i]))
    return labels[idx] if idx < len(labels) else "Neutral"


def dominant_action(bscore: List[float]) -> str:
    """Pick the dominant investor action from the Bscore [buying, selling, holding]."""
    if not bscore or len(bscore) < 3:
        return "Hold"
    labels = ["Buy", "Sell", "Hold"]
    idx = max(range(len(bscore)), key=lambda i: float(bscore[i]))
    return labels[idx] if idx < len(labels) else "Hold"


def _sentiment_breakdown(values: List[float], labels: List[str]) -> str:
    """Turn a score vector such as [0.2, 0.5, 0.3] into 'Greed 50%, Panic 30%, Fear 20%'."""
    if not values:
        return "no data"
    pairs = sorted(
        zip(labels, (float(value) for value in values)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return "%s" % ", ".join(f"{name} {share * 100:.0f}%" for name, share in pairs)


def month_labels(count: int) -> List[str]:
    """Chart labels for the forecast horizon, starting with the month after the current one."""
    now = datetime.now()
    labels = []
    year, month = now.year, now.month
    for _ in range(count):
        month += 1
        if month > 12:
            month = 1
            year += 1
        labels.append(datetime(year, month, 1).strftime("%b"))
    return labels


RANGE_TO_MONTHS = {
    "3M": 3,
    "6M": 6,
    "12M": 12,
}


def apply_date_range(payload: Dict[str, Any], date_range: str) -> Dict[str, Any]:
    updated = dict(payload)
    updated["date_range"] = date_range
    return updated


def build_dashboard_payload(
    ticker: str = "SPY",
    region: str = "United States",
    date_range: str = "3M",
) -> Dict[str, Any]:
    """Map the Forecast pipeline output onto the dashboard contract."""
    pipeline_output = load_pipeline_output()
    monthly_results = pipeline_output["monthly_results"]
    escore = pipeline_output["sentiment"].get("escore", [])
    bscore = pipeline_output["sentiment"].get("bscore", [])

    first_month = monthly_results[0]
    last_month = monthly_results[-1]

    predicted_target = float(last_month["projected_price"])

    first_return = float(first_month["predicted_return"])
    first_price = float(first_month["projected_price"])
    current_price = first_price / (1.0 + first_return / 100.0) if first_return != -100.0 else first_price
    predicted_growth = round(((predicted_target / current_price) - 1.0) * 100.0, 2) if current_price else 0.0

    sentiment_score, sentiment_label = sentiment_from_vectors(escore, bscore)
    market_mood = dominant_emotion(escore)
    investor_action = dominant_action(bscore)

    top_features = last_month.get("top_features", []) or []
    feature_labels = [_feature_label(feature) for feature in top_features]
    feature_weights = [float(feature["weight"]) for feature in top_features]
    feature_explanations = [
        _feature_sentence(feature, f"driver of the month-{last_month['month']} forecast.")
        for feature in top_features
    ]

    forecast_explanations = [
        f"{len(monthly_results)}-month trajectory ends at ${predicted_target:.2f} "
        f"({predicted_growth:+.2f}% against the last close of ${current_price:.2f}).",
        f"News mood: {_sentiment_breakdown(escore, ['Fear', 'Greed', 'Panic'])}. "
        f"Investor stance: {_sentiment_breakdown(bscore, ['Buy', 'Sell', 'Hold'])}. "
        f"Combined sentiment score {sentiment_score:+.2f} ({sentiment_label}).",
    ]
    if top_features:
        strongest = max(top_features, key=lambda feature: abs(float(feature["weight"])))
        signal = strongest.get("explanation") or (
            f"{_feature_label(strongest)} "
            f"({float(strongest['weight']):+.3f}, {strongest['direction']}): "
            f"{str(strongest.get('meaning') or 'local LIME sensitivity').rstrip('.')}"
        )
        forecast_explanations.append(
            f"Strongest LIME signal in month {last_month['month']}: {signal.rstrip('.')}."
        )

    monthly_features = [_build_month_feature_bundle(m) for m in monthly_results]
    selected_month = int(last_month["month"]) if last_month else len(monthly_features)

    payload = {
        "ticker": ticker,
        "region": region,
        "date_range": date_range,
        "generated_at": pipeline_output.get("generated_at"),
        "predicted_target": predicted_target,
        "predicted_growth_pct": predicted_growth,
        "current_price": current_price,
        "last_month_change_pct": round(float(last_month["predicted_return"]), 2),
        "market_mood": market_mood,
        "investor_action": investor_action,
        "market_sentiment_score": sentiment_score,
        "market_sentiment_label": sentiment_label,
        "labels": month_labels(len(monthly_results)),
        "trajectory": [float(month["projected_price"]) for month in monthly_results],
        "forecast_explanations": forecast_explanations,
        "feature_labels": feature_labels,
        "feature_weights": feature_weights,
        "feature_explanations": feature_explanations,
        "selected_month": selected_month,
        "monthly_features": monthly_features
    }
    return apply_date_range(payload, date_range)

def _feature_label(feature: Dict[str, Any]) -> str:
    """Plain-English channel name; older caches only carry the raw column name."""
    return str(feature.get("label") or feature.get("feature") or "unknown input")


def _feature_sentence(feature: Dict[str, Any], tail: str) -> str:
    """One sentence giving the channel's meaning, its LIME weight and what it drives."""
    if feature.get("explanation"):
        # The run already filled the sentence template with this channel's number and month.
        return str(feature["explanation"])
    label = _feature_label(feature)
    weight = float(feature.get("weight", 0.0))
    direction = str(
        feature.get("direction") or ("Bullish (+)" if weight > 0 else "Bearish (-)")
    )
    meaning = str(
        feature.get("meaning") or "local LIME sensitivity for this forecast window"
    ).rstrip(".")
    return f"{label} ({weight:+.3f}, {direction}): {meaning}; {tail}"


def _build_month_feature_bundle(month_entry: Dict[str, Any]) -> Dict[str, Any]:
    month_num = int(month_entry["month"])
    top_features = month_entry.get("top_features", []) or []
    labels = [_feature_label(f) for f in top_features]
    weights = [float(f["weight"]) for f in top_features]
    explanations = [
        _feature_sentence(f, f"driver of the month-{month_num} forecast.")
        for f in top_features
    ]
    return {
        "month": month_num,
        "feature_labels": labels,
        "feature_weights": weights,
        "feature_explanations": explanations,
    }

@app.get("/", response_class=HTMLResponse)
async def forecast_page(
    request: Request,
    region: str = Query("United States"),
    date_range: str = Query("12M"),
):
    data = await asyncio.to_thread(build_dashboard_payload, region=region, date_range=date_range)
    return templates.TemplateResponse(
        request=request,
        name="forecast.html",
        context={"active_tab": "forecast", "data": data},
    )


@app.get("/feature-importance", response_class=HTMLResponse)
async def feature_importance_page(
    request: Request,
    ticker: str = Query("SPY"),
    date_range: str = Query("12M"),
):
    data = await asyncio.to_thread(build_dashboard_payload, ticker=ticker, date_range=date_range)
    return templates.TemplateResponse(
        request=request,
        name="feature_importance.html",
        context={"active_tab": "importance", "data": data},
    )


@app.get("/api/predict", response_model=ForecastResponse)
async def api_predict(
    ticker: str = Query("SPY"),
    region: str = Query("United States"),
    date_range: str = Query("12M"),
):
    payload = await asyncio.to_thread(
        build_dashboard_payload, ticker=ticker, region=region, date_range=date_range
    )
    ts = datetime.now().strftime("%H:%M:%S")
    print(
        f"[{ts}] [DASHBOARD UPDATED] ticker={payload['ticker']} | range={payload['date_range']} | "
        f"points={len(payload['trajectory'])} | target={payload['predicted_target']:.2f} | "
        f"growth={payload['predicted_growth_pct']:+.2f}%",
        flush=True,
    )
    return JSONResponse(content=payload)


@app.post("/api/predict/refresh")
async def api_predict_refresh():
    """Re-run the whole pipeline (Model + LIME + forecast) and refresh the dashboard."""
    state = await asyncio.to_thread(start_prediction_refresh)
    ts = datetime.now().strftime("%H:%M:%S")
    print(
        f"[{ts}] [DASHBOARD REFRESH] status={state['status']} started_at={state['started_at']}",
        flush=True,
    )
    return JSONResponse(content=state)


@app.get("/api/predict/status")
async def api_predict_status():
    with _job_lock:
        state = dict(JOB)
    state["cache_generated_at"] = (
        _pipeline_output.get("generated_at") if _pipeline_output else None
    )
    return JSONResponse(content=state, headers={"Cache-Control": "no-store"})
