document.addEventListener("DOMContentLoaded", () => {
  const rawEl = document.getElementById("dashboard-data");
  if (!rawEl) return;

  let data = JSON.parse(rawEl.textContent);
  let lineChart = null;
  let barChart = null;

  let fullLabels = [...(data.labels || [])];
  let fullTrajectory = [...(data.trajectory || [])];

  function getBarColors(weights) {
    return (weights || []).map((w) => (Number(w) >= 0 ? "#16a34a" : "#dc2626"));
  }

  function renderExplanations(listId, items) {
    const ul = document.getElementById(listId);
    if (!ul || !Array.isArray(items)) return;
    ul.innerHTML = items
      .map(
        (text) => `
        <li class="explanation-pill">
          <span class="bullet-dot"></span>
          <span>${text}</span>
        </li>`
      )
      .join("");
  }

  function updateLineChart(labels, trajectory) {
    if (!lineChart) {
      console.warn("Forecast lineChart instance not found.");
      return;
    }
    lineChart.data.labels = [...labels];
    lineChart.data.datasets[0].data = [...trajectory];
    lineChart.update();
  }

  function applyMonthFeatures(datasetSource, monthNum) {
    const list = datasetSource.monthly_features || [];
    if (!list.length) return;

    const targetMonth = Number(monthNum);
    const bundle =
      list.find((item) => Number(item.month) === targetMonth) || list[list.length - 1];

    if (barChart) {
      barChart.data.labels = [...bundle.feature_labels];
      barChart.data.datasets[0].data = [...bundle.feature_weights];
      barChart.data.datasets[0].backgroundColor = getBarColors(bundle.feature_weights);
      barChart.update();
    }

    renderExplanations("importanceExplanationList", bundle.feature_explanations);
  }

  const lineCanvas = document.getElementById("forecastLineChart");
  if (lineCanvas) {
    lineChart = new Chart(lineCanvas, {
      type: "line",
      data: {
        labels: data.labels,
        datasets: [
          {
            label: "Forecasted Price ($)",
            data: data.trajectory,
            borderColor: "#1d56d8",
            backgroundColor: "#1d56d8",
            borderWidth: 2,
            pointRadius: 3.5,
            pointHoverRadius: 5,
            tension: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `$${Number(ctx.parsed.y).toFixed(2)}`,
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            title: {
              display: true,
              text: "Time Period",
              color: "#64748b",
              font: { size: 12, weight: "500" },
            },
            ticks: { color: "#64748b" },
          },
          y: {
            grid: { color: "#e2e8f0" },
            title: {
              display: true,
              text: "Price ($)",
              color: "#64748b",
              font: { size: 12, weight: "500" },
            },
            ticks: { color: "#64748b" },
          },
        },
      },
    });
  }

  const barCanvas = document.getElementById("featureImportanceChart");
  if (barCanvas) {
    barChart = new Chart(barCanvas, {
      type: "bar",
      data: {
        labels: data.feature_labels,
        datasets: [
          {
            label: "LIME local sensitivity (window)",
            data: data.feature_weights,
            backgroundColor: getBarColors(data.feature_weights),
            borderRadius: {
              topLeft: 12,
              topRight: 12,
              bottomLeft: 12,
              bottomRight: 12,
            },
            borderSkipped: false,
            barPercentage: 0.72,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const val = Number(ctx.parsed.y);
                return `Weight: ${val >= 0 ? "+" : ""}${val.toFixed(4)}`;
              },
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: "#0f172a",
              font: { size: 12, weight: "500" },
              maxRotation: 42,
              minRotation: 42,
            },
          },
          y: {
            grid: { color: "#e2e8f0" },
            ticks: {
              color: "#64748b",
              stepSize: 0.1,
            },
          },
        },
      },
    });
  }

  const monthSelect = document.getElementById("monthSelect");
  if (monthSelect) {
    monthSelect.addEventListener("change", (event) => {
      applyMonthFeatures(data, event.target.value);
    });
  }

  const RANGE_TO_MONTHS = {
    "3M": 3,
    "Last 3 Months": 3,
    "6M": 6,
    "Last 6 Months": 6,
    "7M": 7,
    "Last 7 Months": 7,
    "12M": 12,
    "Last 12 Months": 12,
  };

  const dateRangeSelect = document.getElementById("dateRangeSelect");
  if (dateRangeSelect) {
    dateRangeSelect.addEventListener("change", (event) => {
      const selectedRange = event.target.value;
      const months = RANGE_TO_MONTHS[selectedRange] ?? fullLabels.length;

      updateLineChart(fullLabels.slice(0, months), fullTrajectory.slice(0, months));
    });
  }

  function paintPayload(updated) {
    data = updated;

    if (Array.isArray(updated.labels) && updated.labels.length > fullLabels.length) {
      fullLabels = [...updated.labels];
      fullTrajectory = [...(updated.trajectory || [])];
    }

    const targetEl = document.getElementById("predictedTarget");
    if (targetEl) targetEl.textContent = Number(updated.predicted_target).toFixed(2);

    const growthText = `${updated.predicted_growth_pct >= 0 ? "+" : ""}${Number(
      updated.predicted_growth_pct
    ).toFixed(2)}% growth`;
    document.querySelectorAll(".growth-value").forEach((el) => {
      el.textContent = growthText;
    });

    const currentEl = document.getElementById("currentPrice");
    if (currentEl) currentEl.textContent = Number(updated.current_price).toFixed(2);

    const moodEl = document.getElementById("marketMood");
    if (moodEl) moodEl.textContent = updated.market_mood;

    const actionEl = document.getElementById("investorAction");
    if (actionEl) actionEl.textContent = updated.investor_action;

    const scoreEl = document.getElementById("sentimentScore");
    if (scoreEl) scoreEl.textContent = Number(updated.market_sentiment_score).toFixed(2);

    const sentimentEl = document.getElementById("sentimentLabel");
    if (sentimentEl) sentimentEl.textContent = updated.market_sentiment_label;

    const updatedEl = document.getElementById("lastUpdated");
    if (updatedEl && updated.generated_at) updatedEl.textContent = updated.generated_at;

    if (lineChart) {
      lineChart.data.labels = updated.labels;
      lineChart.data.datasets[0].data = updated.trajectory;
      lineChart.update();
      renderExplanations("forecastExplanationList", updated.forecast_explanations);
    }

    if (barChart) {
      if (monthSelect && monthSelect.value) {
        applyMonthFeatures(updated, monthSelect.value);
      } else {
        barChart.data.labels = updated.feature_labels;
        barChart.data.datasets[0].data = updated.feature_weights;
        barChart.data.datasets[0].backgroundColor = getBarColors(updated.feature_weights);
        barChart.update();
        renderExplanations("importanceExplanationList", updated.feature_explanations);
      }
    }
  }

  function showToast(message, tone) {
    const toast = document.getElementById("toast");
    if (!toast) return;
    toast.textContent = message;
    toast.className = "toast" + (tone ? ` toast-${tone}` : "");
    toast.hidden = false;
    window.clearTimeout(showToast._timer);
    showToast._timer = window.setTimeout(() => {
      toast.hidden = true;
    }, 10000);
  }

  function confirmPrediction(state, refreshed) {
    const when = state.generated_at || refreshed.generated_at || "just now";
    showToast(`Prediction updated: new 12-month forecast generated at ${when}.`, "success");
    if ("Notification" in window && Notification.permission === "granted") {
      try {
        new Notification("FINFORECAST AI", {
          body: `New prediction ready (${when}). The dashboard has been refreshed.`,
        });
      } catch (err) {
        console.warn("Desktop notification unavailable:", err);
      }
    }
  }

  const predictBtn = document.getElementById("predictBtn");
  let currentQuery = new URLSearchParams({ ticker: "SPY", date_range: "12M" });

  async function pollPredictionStatus() {
    let state;
    try {
      const res = await fetch("/api/predict/status", { cache: "no-store" });
      state = await res.json();
    } catch (err) {
      console.error("Status check failed:", err);
      if (predictBtn) {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict";
      }
      return;
    }

    if (state.status === "running") {
      if (predictBtn) {
        predictBtn.disabled = true;
        predictBtn.textContent = "Running...";
      }
      window.setTimeout(pollPredictionStatus, 5000);
      return;
    }

    if (state.status === "completed") {
      try {
        const res = await fetch(`/api/predict?${currentQuery.toString()}`, { cache: "no-store" });
        const refreshed = await res.json();
        paintPayload(refreshed);
        confirmPrediction(state, refreshed);
      } catch (err) {
        console.error("Could not load the refreshed prediction:", err);
        showToast("Prediction finished, but the dashboard could not reload it.", "error");
      }
    } else if (state.status === "failed") {
      showToast(`Prediction failed: ${state.error || "unknown error"}`, "error");
    }

    if (predictBtn) {
      predictBtn.disabled = false;
      predictBtn.textContent = "Predict";
    }
  }

  if (predictBtn) {
    predictBtn.addEventListener("click", async () => {
      if ("Notification" in window && Notification.permission === "default") {
        try {
          await Notification.requestPermission();
        } catch (err) {
          console.warn("Notification permission request failed:", err);
        }
      }

      const dateRange = dateRangeSelect?.value || "12M";
      const ticker = document.getElementById("stockSelect")?.value || "SPY";
      currentQuery = new URLSearchParams({ ticker, date_range: dateRange });

      predictBtn.disabled = true;
      predictBtn.textContent = "Running...";
      showToast(
        "Running the full FINFORECAST pipeline. You will be notified when the new prediction is ready."
      );

      try {
        const res = await fetch("/api/predict/refresh", { method: "POST" });
        const state = await res.json();
        if (state.status === "running" || state.status === "completed") {
          window.setTimeout(pollPredictionStatus, 1500);
        }
      } catch (err) {
        console.error("Could not start the prediction run:", err);
        showToast("Could not start the prediction run. Check the server log.", "error");
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict";
      }
    });

    // A run may already be in flight (page reload): keep tracking it silently.
    fetch("/api/predict/status", { cache: "no-store" })
      .then((res) => res.json())
      .then((state) => {
        if (state.status === "running") {
          predictBtn.disabled = true;
          predictBtn.textContent = "Running...";
          window.setTimeout(pollPredictionStatus, 5000);
        }
      })
      .catch(() => {});
  }
});
