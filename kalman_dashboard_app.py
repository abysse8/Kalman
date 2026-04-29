
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from flask import Flask, request, render_template_string, send_from_directory, jsonify

API_KEY = os.environ.get("APCA_API_KEY_ID", "")
API_SECRET = os.environ.get("APCA_API_SECRET_KEY", "")

DATA_BASE = "https://data.alpaca.markets"
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

DEFAULT_SYMBOLS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "ORCL", "QCOM", "INTC", "ADBE", "CSCO",
    "MU", "PLTR", "UBER", "SHOP", "PYPL", "ARM", "SNOW",
    "SPY", "QQQ", "IWM", "XLF", "XLK", "SMH", "TSM", "ASML"
]

TIMEFRAME_REPLAY = "1Day"
REPLAY_DAYS = 90
STALE_SECONDS = 180

Q_LEVEL = 0.8
Q_SLOPE = 0.03
R = 4.0

HEADERS = {
    "APCA-API-KEY-ID": API_KEY,
    "APCA-API-SECRET-KEY": API_SECRET,
}

app = Flask(__name__)

HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Kalman Market Dashboard</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2a;
      --panel2: #182033;
      --text: #e8eefc;
      --muted: #9cb0d6;
      --accent: #7aa2ff;
      --good: #44d17a;
      --bad: #ff6b7a;
      --warn: #ffca57;
      --border: #27314d;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: linear-gradient(180deg, #0b1020 0%, #0d1327 100%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .wrap {
      max-width: 1400px;
      margin: 0 auto;
      padding: 24px;
    }
    .hero {
      display: flex;
      justify-content: space-between;
      gap: 24px;
      align-items: start;
      margin-bottom: 20px;
    }
    .hero h1 {
      margin: 0 0 8px 0;
      font-size: 34px;
    }
    .hero p {
      margin: 0;
      color: var(--muted);
      max-width: 780px;
      line-height: 1.5;
    }
    .panel {
      background: rgba(19,26,42,0.95);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 12px 40px rgba(0,0,0,0.25);
    }
    .controls {
      display: grid;
      grid-template-columns: 2fr 0.8fr 0.8fr 0.8fr 0.8fr auto;
      gap: 12px;
      margin-bottom: 18px;
    }
    input, button {
      width: 100%;
      border-radius: 12px;
      border: 1px solid var(--border);
      padding: 12px 14px;
      background: var(--panel2);
      color: var(--text);
      font-size: 14px;
    }
    button {
      background: linear-gradient(135deg, #5b8cff 0%, #7a5cff 100%);
      border: none;
      font-weight: 600;
      cursor: pointer;
    }
    .status {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }
    .chip {
      background: #10182c;
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 8px 12px;
      border-radius: 999px;
      font-size: 13px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      overflow: hidden;
      border-radius: 14px;
    }
    th, td {
      padding: 12px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      font-size: 14px;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      background: rgba(255,255,255,0.02);
      position: sticky;
      top: 0;
    }
    tr:hover td {
      background: rgba(255,255,255,0.02);
    }
    .good { color: var(--good); font-weight: 700; }
    .bad { color: var(--bad); font-weight: 700; }
    .hold { color: var(--warn); font-weight: 700; }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 18px;
      margin-top: 18px;
    }
    .card h3 {
      margin: 0 0 12px 0;
      font-size: 18px;
    }
    .imgbox {
      background: #0c1325;
      border-radius: 14px;
      padding: 10px;
      border: 1px solid var(--border);
    }
    .imgbox img {
      width: 100%;
      display: block;
      border-radius: 10px;
    }
    .small {
      color: var(--muted);
      font-size: 13px;
      margin-top: 8px;
    }
    .footer {
      color: var(--muted);
      font-size: 13px;
      margin-top: 18px;
    }
    @media (max-width: 1100px) {
      .controls { grid-template-columns: 1fr; }
      .grid { grid-template-columns: 1fr; }
      .hero { flex-direction: column; }
    }
  </style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>Kalman Market Dashboard</h1>
      <p>Fallback historical replay scanner with per-symbol 2-state Kalman filter, local graph export, and multi-step forecast path projected several bars into the future.</p>
    </div>
    <div class="panel">
      <div><strong>Server</strong> http://localhost:8000</div>
      <div class="small">Expose with ngrok after launch.</div>
    </div>
  </div>

  <form method="get" class="panel">
    <div class="controls">
      <input name="symbols" value="{{ symbols_text }}" placeholder="Comma-separated symbols">
      <input name="days" type="number" min="10" max="365" value="{{ days }}">
      <input name="top_n" type="number" min="1" max="20" value="{{ top_n }}">
      <input name="future_steps" type="number" min="1" max="30" value="{{ future_steps }}">
      <input name="timeframe" value="{{ timeframe }}">
      <button type="submit">Run scan</button>
    </div>
    <div class="status">
      <div class="chip">Fresh live bars detected: {{ fresh_count }}</div>
      <div class="chip">Fallback replay timeframe: {{ timeframe }}</div>
      <div class="chip">Replay days: {{ days }}</div>
      <div class="chip">Forecast horizon: {{ future_steps }} bars</div>
      <div class="chip">Saved plots: ./plots</div>
    </div>
  </form>

  <div class="panel">
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Symbol</th>
          <th>Price</th>
          <th>Level</th>
          <th>Slope</th>
          <th>Innovation</th>
          <th>Score</th>
          <th>Signal</th>
          <th>Forecast last</th>
        </tr>
      </thead>
      <tbody>
      {% for r in results %}
        <tr>
          <td>{{ loop.index }}</td>
          <td><strong>{{ r.symbol }}</strong></td>
          <td>{{ "%.2f"|format(r.price) }}</td>
          <td>{{ "%.2f"|format(r.level) }}</td>
          <td>{{ "%.4f"|format(r.slope) }}</td>
          <td>{{ "%.2f"|format(r.innovation) }}</td>
          <td>{{ "%.4f"|format(r.score) }}</td>
          <td class="{% if r.signal == 'enter_long' %}good{% elif r.signal == 'exit_long' %}bad{% else %}hold{% endif %}">
            {{ r.signal }}
          </td>
          <td>{{ "%.2f"|format(r.future_levels[-1]) if r.future_levels else "n/a" }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>

  <div class="grid">
    {% for r in plot_results %}
      <div class="panel card">
        <h3>{{ r.symbol }} — score {{ "%.4f"|format(r.score) }}</h3>
        <div class="imgbox">
          <img src="/plots/{{ r.plot_file }}" alt="{{ r.symbol }} plot">
        </div>
        <div class="small">Signal: {{ r.signal }}. Final forecast path projects the state forward multiple times, one bar at a time, for {{ future_steps }} bars.</div>
      </div>
    {% endfor %}
  </div>

  <div class="footer">
    This is a ranking view from a very simple local-linear Kalman model. It is not investment advice and it is not robust enough for live money without a lot more validation.
  </div>
</div>
</body>
</html>
"""

def predict_state(x):
    level, slope = x
    return [level + slope, slope]

def predict_cov(P):
    F = [[1.0, 1.0], [0.0, 1.0]]
    Q = [[Q_LEVEL, 0.0], [0.0, Q_SLOPE]]

    FP = [
        [
            F[0][0] * P[0][0] + F[0][1] * P[1][0],
            F[0][0] * P[0][1] + F[0][1] * P[1][1],
        ],
        [
            F[1][0] * P[0][0] + F[1][1] * P[1][0],
            F[1][0] * P[0][1] + F[1][1] * P[1][1],
        ],
    ]

    Ft = [[1.0, 0.0], [1.0, 1.0]]

    FPFt = [
        [
            FP[0][0] * Ft[0][0] + FP[0][1] * Ft[1][0],
            FP[0][0] * Ft[0][1] + FP[0][1] * Ft[1][1],
        ],
        [
            FP[1][0] * Ft[0][0] + FP[1][1] * Ft[1][0],
            FP[1][0] * Ft[0][1] + FP[1][1] * Ft[1][1],
        ],
    ]

    return [
        [FPFt[0][0] + Q[0][0], FPFt[0][1] + Q[0][1]],
        [FPFt[1][0] + Q[1][0], FPFt[1][1] + Q[1][1]],
    ]

def kalman_update(x_pred, P_pred, z):
    y = z - x_pred[0]
    S = P_pred[0][0] + R

    K0 = P_pred[0][0] / S
    K1 = P_pred[1][0] / S

    x_new = [
        x_pred[0] + K0 * y,
        x_pred[1] + K1 * y,
    ]

    P_new = [
        [
            (1.0 - K0) * P_pred[0][0],
            (1.0 - K0) * P_pred[0][1],
        ],
        [
            P_pred[1][0] - K1 * P_pred[0][0],
            P_pred[1][1] - K1 * P_pred[0][1],
        ],
    ]

    return x_new, P_new, y

def score_symbol(price, level, slope, innovation):
    gap = price - level
    return (2.0 * slope) + (0.25 * gap) - (0.05 * abs(innovation))

def signal_from_state(price, level, slope):
    gap = price - level
    if slope > 0.03 and gap > 0.10:
        return "enter_long"
    if slope < -0.01 or gap < 0.0:
        return "exit_long"
    return "hold"

def get_latest_bars(symbols):
    if not API_KEY or not API_SECRET:
        return {}
    url = f"{DATA_BASE}/v2/stocks/bars/latest"
    params = {
        "symbols": ",".join(symbols),
        "feed": "iex",
    }
    r = requests.get(url, headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    return r.json().get("bars", {})

def get_historical_bars_one_symbol(symbol, timeframe="1Day", days=90):
    if not API_KEY or not API_SECRET:
        raise RuntimeError("Missing Alpaca API environment variables")
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    url = f"{DATA_BASE}/v2/stocks/bars"
    params = {
        "symbols": symbol,
        "timeframe": timeframe,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "feed": "iex",
        "limit": 10000,
        "adjustment": "raw",
        "sort": "asc",
    }

    all_bars = []
    page_token = None

    while True:
        if page_token:
            params["page_token"] = page_token
        elif "page_token" in params:
            del params["page_token"]

        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        r.raise_for_status()
        payload = r.json()

        bars = payload.get("bars", {}).get(symbol, [])
        all_bars.extend(bars)

        page_token = payload.get("next_page_token")
        if not page_token:
            break

    return all_bars

def project_future_path_multi_step(level, slope, steps):
    future_levels = []
    x = [level, slope]
    for _ in range(steps):
        x = predict_state(x)
        future_levels.append(x[0])
    return future_levels

def replay_symbol(symbol, bars, future_steps=5):
    if not bars:
        return None

    x_est = None
    P = [[10.0, 0.0], [0.0, 1.0]]

    history = {
        "t": [],
        "close": [],
        "level": [],
        "slope": [],
        "innovation": [],
    }

    for bar in bars:
        z = float(bar["c"])
        ts = bar["t"]

        if x_est is None:
            x_est = [z, 0.0]
            history["t"].append(ts)
            history["close"].append(z)
            history["level"].append(z)
            history["slope"].append(0.0)
            history["innovation"].append(0.0)
            continue

        x_pred = predict_state(x_est)
        P_pred = predict_cov(P)
        x_est, P, innovation = kalman_update(x_pred, P_pred, z)

        history["t"].append(ts)
        history["close"].append(z)
        history["level"].append(x_est[0])
        history["slope"].append(x_est[1])
        history["innovation"].append(innovation)

    price = history["close"][-1]
    level = history["level"][-1]
    slope = history["slope"][-1]
    innovation = history["innovation"][-1]
    score = score_symbol(price, level, slope, innovation)
    signal = signal_from_state(price, level, slope)
    future_levels = project_future_path_multi_step(level, slope, future_steps)

    return {
        "symbol": symbol,
        "price": price,
        "level": level,
        "slope": slope,
        "innovation": innovation,
        "score": score,
        "signal": signal,
        "future_levels": future_levels,
        "history": history,
    }

def scan_universe(symbols, timeframe="1Day", days=90, future_steps=5):
    results = []
    for symbol in symbols:
        try:
            bars = get_historical_bars_one_symbol(symbol, timeframe=timeframe, days=days)
            result = replay_symbol(symbol, bars, future_steps=future_steps)
            if result is not None:
                results.append(result)
        except Exception as e:
            print(f"scan error for {symbol}: {e}")
    results.sort(key=lambda x: x["score"], reverse=True)
    return results

def save_symbol_plot(result, future_steps=5):
    h = result["history"]
    close_hist = h["close"]
    level_hist = h["level"]
    last_level = level_hist[-1]
    future_levels = result["future_levels"]

    hist_x = list(range(len(close_hist)))
    future_x = list(range(len(close_hist), len(close_hist) + future_steps))

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.plot(hist_x, close_hist, label="Close")
    ax1.plot(hist_x, level_hist, label="Kalman level")
    ax1.plot([hist_x[-1]] + future_x, [last_level] + future_levels, label=f"{future_steps}-bar forecast")
    ax1.axvline(hist_x[-1], linestyle="--")
    ax1.set_title(f"{result['symbol']} price + forecast")
    ax1.legend()

    ax2.plot(h["slope"], label="Slope")
    ax2.axhline(0.0, linestyle="--")
    ax2.set_title(f"{result['symbol']} slope")
    ax2.legend()

    fig.tight_layout()
    filename = f"{result['symbol']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = PLOTS_DIR / filename
    fig.savefig(filepath, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return filename

def count_fresh_live_bars(symbols):
    try:
        latest = get_latest_bars(symbols)
    except Exception:
        return 0
    now = datetime.now(timezone.utc)
    fresh_count = 0
    for _, bar in latest.items():
        try:
            ts = datetime.fromisoformat(bar["t"].replace("Z", "+00:00"))
            age = (now - ts).total_seconds()
            if age <= STALE_SECONDS:
                fresh_count += 1
        except Exception:
            pass
    return fresh_count

@app.route("/")
def index():
    symbols_text = request.args.get("symbols", ",".join(DEFAULT_SYMBOLS))
    timeframe = request.args.get("timeframe", TIMEFRAME_REPLAY)
    days = int(request.args.get("days", REPLAY_DAYS))
    top_n = int(request.args.get("top_n", 10))
    future_steps = int(request.args.get("future_steps", 5))

    symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]
    fresh_count = count_fresh_live_bars(symbols[:50])

    results = scan_universe(symbols, timeframe=timeframe, days=days, future_steps=future_steps)
    results = results[:top_n]

    plot_results = []
    for r in results[: min(6, len(results))]:
        plot_file = save_symbol_plot(r, future_steps=future_steps)
        rr = dict(r)
        rr["plot_file"] = plot_file
        plot_results.append(rr)

    return render_template_string(
        HTML,
        results=results,
        plot_results=plot_results,
        symbols_text=",".join(symbols),
        timeframe=timeframe,
        days=days,
        top_n=top_n,
        future_steps=future_steps,
        fresh_count=fresh_count,
    )

@app.route("/plots/<path:filename>")
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)

@app.route("/health")
def health():
    return jsonify({"ok": True, "plots_dir": str(PLOTS_DIR.resolve())})

if __name__ == "__main__":
    print("Starting dashboard on http://0.0.0.0:8000")
    print(f"Plots will be saved under {PLOTS_DIR.resolve()}")
    app.run(host="0.0.0.0", port=8000, debug=False)
