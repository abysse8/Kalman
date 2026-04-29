import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pywt
import requests
from flask import Flask, jsonify, render_template_string, request, send_from_directory

DATA_CACHE = {}
CACHE_TTL_SECONDS = 6 * 60 * 60
MAX_WORKERS = 8

API_KEY = os.environ.get("APCA_API_KEY_ID", "")
API_SECRET = os.environ.get("APCA_API_SECRET_KEY", "")
DATA_BASE = "https://data.alpaca.markets"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

CACHE_DIR = Path("data_cache")
CACHE_DIR.mkdir(exist_ok=True)

GROUPS = {
    "Semis 1": ["AMD", "NVDA", "AVGO"],
    "Semis 2": ["MU", "ARM", "TSM"],
    "Mega Tech": ["AAPL", "MSFT", "GOOGL"],
    "AI Cloud": ["PLTR", "SNOW", "CRM"],
    "Ecommerce": ["AMZN", "SHOP", "BABA"],
    "China Tech": ["JD", "BABA", "NIO"],
    "EVs": ["TSLA", "NIO", "XPEV"],
    "Defense Space": ["LMT", "RKLB", "ASTS"],
    "Indexes": ["SPY", "QQQ", "IWM"],
    "Tech ETFs": ["QQQ", "XLK", "SMH"],
    "Payments": ["PYPL", "SQ", "COIN"],
    "Spec Tech": ["SMCI", "APLD", "IREN"],
    "Crypto Proxies": ["COIN", "MSTR", "MARA"],
    "Meme Spec": ["GME", "DJT", "UPST"],
}

TIMEFRAME_REPLAY = "1Day"
REPLAY_DAYS = 365
FUTURE_STEPS = 5
WALK_TRAIN_DAYS = 180
WALK_TEST_DAYS = 30
ROTATION_TOP_N = 3

STARTING_CASH = 1000.0
TRADE_FEE_RATE = 0.001
SLIPPAGE_RATE = 0.0005
MAX_POSITION_FRACTION = 1.0
STOP_LOSS_PCT = -0.12
TRAILING_STOP_PCT = -0.10

TREND_WINDOW = 20
GROUP_TREND_WINDOW = 30
GROUP_RETURN_SMOOTHING_WINDOW = 10
ENTER_TREND_PCT = 0.0015
EXIT_TREND_PCT = -0.0015
ENTER_GROUP_TREND_PCT = 0.0005
ENTER_GAP_PCT = 0.002
EXIT_GAP_PCT = -0.025
BULLISH_HOLD_TREND_PCT = 0.0005
BULLISH_HOLD_GROUP_TREND_PCT = 0.0003
EARLY_RECOVERY_ACCEL = 0.02
TURNOVER_COST_RATE = TRADE_FEE_RATE + SLIPPAGE_RATE

PARAMETER_GRID = [
    {"enter_trend_pct": 0.0010, "exit_trend_pct": -0.0010, "enter_group_trend_pct": 0.0003, "trailing_stop_pct": -0.08},
    {"enter_trend_pct": 0.0015, "exit_trend_pct": -0.0015, "enter_group_trend_pct": 0.0005, "trailing_stop_pct": -0.10},
    {"enter_trend_pct": 0.0020, "exit_trend_pct": -0.0020, "enter_group_trend_pct": 0.0007, "trailing_stop_pct": -0.12},
    {"enter_trend_pct": 0.0025, "exit_trend_pct": -0.0025, "enter_group_trend_pct": 0.0010, "trailing_stop_pct": -0.15},
]

Q_LEVEL = 0.8
Q_SLOPE = 0.03
Q_ACCEL = 0.005
R_MEAS = 4.0
CROSS_RHO = 0.25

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
  <title>Multidimensional Kalman Dashboard</title>
  <style>
    body { margin:0; background:#0b1020; color:#e8eefc; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; }
    .wrap { max-width:1500px; margin:0 auto; padding:24px; }
    h1 { margin:0 0 8px 0; font-size:34px; }
    p { color:#9cb0d6; line-height:1.45; }
    .panel { background:#131a2a; border:1px solid #27314d; border-radius:18px; padding:18px; margin-bottom:18px; box-shadow:0 12px 40px rgba(0,0,0,.25); overflow-x:auto; }
    .controls { display:grid; grid-template-columns:1fr 1fr 1fr 1fr 1fr auto; gap:12px; }
    input, button { border-radius:12px; border:1px solid #27314d; padding:12px 14px; background:#182033; color:#e8eefc; font-size:14px; width:100%; }
    button { background:linear-gradient(135deg,#5b8cff,#7a5cff); border:none; font-weight:700; cursor:pointer; }
    table { width:100%; border-collapse:collapse; min-width:1200px; }
    th, td { padding:11px 10px; border-bottom:1px solid #27314d; text-align:left; font-size:14px; white-space:nowrap; }
    th { color:#9cb0d6; }
    .good { color:#44d17a; font-weight:700; }
    .bad { color:#ff6b7a; font-weight:700; }
    .hold { color:#ffca57; font-weight:700; }
    .grid { display:grid; grid-template-columns:repeat(2,1fr); gap:18px; }
    .card img { width:100%; border-radius:12px; background:#0c1325; border:1px solid #27314d; }
    .small { color:#9cb0d6; font-size:13px; }
    @media(max-width:1000px){ .controls,.grid{grid-template-columns:1fr;} }
  </style>
</head>
<body>
<div class="wrap">
  <h1>Multidimensional Kalman Dashboard</h1>
  <p>This scans related asset groups, runs Kalman features, then compares simple momentum against Kalman-feature rotation. This is simulation only, not live trading.</p>

  <form method="get" class="panel">
    <div class="controls">
      <input name="days" value="{{ days }}" placeholder="Replay days">
      <input name="future_steps" value="{{ future_steps }}" placeholder="Future steps">
      <input name="top_n" value="{{ top_n }}" placeholder="Top N">
      <input name="plot_n" value="{{ plot_n }}" placeholder="Plot groups">
      <input name="walk_symbol" value="{{ walk_symbol }}" placeholder="Walk symbol">
      <button type="submit">Run backtest</button>
    </div>
    <p class="small">Timeframe is {{ timeframe }}. Data cache is reused for {{ cache_hours }} hours.</p>
  </form>

  {% if rotation %}
  <div class="panel card">
    <h3>Walk-forward portfolio rotation</h3>
    <p class="small">This compares equal-weight buy and hold, simple momentum top-{{ rotation.top_n }}, Kalman-feature top-{{ rotation.top_n }}, and wavelet momentum top-{{ rotation.top_n }}.</p>
    <img src="/plots/{{ rotation.plot_file }}">
    <table>
      <thead>
        <tr><th>Strategy</th><th>Final equity</th><th>Total return</th><th>Max drawdown</th></tr>
      </thead>
      <tbody>
        <tr><td>Equal-weight buy hold</td><td>{{ "%.2f"|format(rotation.summary.equal_weight_final) }}</td><td class="{% if rotation.summary.equal_weight_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(rotation.summary.equal_weight_return_pct) }}%</td><td class="bad">{{ "%.2f"|format(rotation.summary.equal_weight_max_drawdown_pct) }}%</td></tr>
        <tr><td>Simple momentum rotation</td><td>{{ "%.2f"|format(rotation.summary.momentum_final) }}</td><td class="{% if rotation.summary.momentum_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(rotation.summary.momentum_return_pct) }}%</td><td class="bad">{{ "%.2f"|format(rotation.summary.momentum_max_drawdown_pct) }}%</td></tr>
        <tr><td>Kalman-feature rotation</td><td>{{ "%.2f"|format(rotation.summary.kalman_final) }}</td><td class="{% if rotation.summary.kalman_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(rotation.summary.kalman_return_pct) }}%</td><td class="bad">{{ "%.2f"|format(rotation.summary.kalman_max_drawdown_pct) }}%</td></tr>
        <tr><td>Wavelet momentum rotation</td><td>{{ "%.2f"|format(rotation.summary.wavelet_final) }}</td><td class="{% if rotation.summary.wavelet_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(rotation.summary.wavelet_return_pct) }}%</td><td class="bad">{{ "%.2f"|format(rotation.summary.wavelet_max_drawdown_pct) }}%</td></tr>
      </tbody>
    </table>

    <h4>Rotation trade log</h4>
    <table>
      <thead>
        <tr>
          <th>Segment</th><th>Test start</th>
          <th>Momentum holds</th><th>Momentum buys</th><th>Momentum sells</th>
          <th>Kalman holds</th><th>Kalman buys</th><th>Kalman sells</th>
          <th>Wavelet holds</th><th>Wavelet buys</th><th>Wavelet sells</th>
        </tr>
      </thead>
      <tbody>
      {% for e in rotation.rotation_events %}
        <tr>
          <td>{{ loop.index }}</td><td>{{ e.test_start }}</td>
          <td>{{ e.momentum_holds|join(", ") }}</td><td class="good">{{ e.momentum_buys|join(", ") }}</td><td class="bad">{{ e.momentum_sells|join(", ") }}</td>
          <td>{{ e.kalman_holds|join(", ") }}</td><td class="good">{{ e.kalman_buys|join(", ") }}</td><td class="bad">{{ e.kalman_sells|join(", ") }}</td>
          <td>{{ e.wavelet_holds|join(", ") }}</td><td class="good">{{ e.wavelet_buys|join(", ") }}</td><td class="bad">{{ e.wavelet_sells|join(", ") }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
  {% endif %}

  {% if walk_forward %}
  <div class="panel card">
    <h3>Single-symbol walk-forward validation for {{ walk_forward.symbol }}</h3>
    <p class="small">Training window: {{ walk_forward.train_days }} bars. Test window: {{ walk_forward.test_days }} bars.</p>
    <img src="/plots/{{ walk_forward.plot_file }}">
    <table>
      <thead>
        <tr><th>Segment</th><th>Train start</th><th>Train end</th><th>Test start</th><th>Test end</th><th>Chosen trend</th><th>Chosen stop</th><th>Train score</th><th>Test strategy</th><th>Test buy hold</th><th>Excess</th></tr>
      </thead>
      <tbody>
      {% for s in walk_forward.segments %}
        <tr>
          <td>{{ loop.index }}</td><td>{{ s.train_start }}</td><td>{{ s.train_end }}</td><td>{{ s.test_start }}</td><td>{{ s.test_end }}</td>
          <td>{{ "%.4f"|format(100 * s.params.enter_trend_pct) }}%</td><td>{{ "%.2f"|format(100 * s.params.trailing_stop_pct) }}%</td><td>{{ "%.4f"|format(s.train_score) }}</td>
          <td class="{% if s.test_strategy_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(s.test_strategy_return_pct) }}%</td>
          <td class="{% if s.test_buy_hold_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(s.test_buy_hold_return_pct) }}%</td>
          <td class="{% if s.test_excess_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(s.test_excess_return_pct) }}%</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
  {% endif %}

  <div class="panel">
    <h3>Top research candidates</h3>
    <table>
      <thead><tr><th>Rank</th><th>Group</th><th>Symbol</th><th>Strategy</th><th>Buy hold</th><th>Excess</th><th>Max drawdown</th><th>Trades</th><th>Fees</th><th>Sharpe</th><th>Score</th></tr></thead>
      <tbody>
      {% for c in candidates %}
        <tr>
          <td>{{ loop.index }}</td><td>{{ c.group }}</td><td><strong>{{ c.symbol }}</strong></td>
          <td class="{% if c.strategy_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(c.strategy_return_pct) }}%</td>
          <td class="{% if c.buy_hold_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(c.buy_hold_return_pct) }}%</td>
          <td class="{% if c.excess_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(c.excess_return_pct) }}%</td>
          <td class="bad">{{ "%.2f"|format(c.max_drawdown_pct) }}%</td><td>{{ c.trade_count }}</td><td>{{ "%.2f"|format(c.total_fees) }}</td><td>{{ "%.2f"|format(c.sharpe) }}</td><td>{{ "%.4f"|format(c.score) }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>

  <div class="panel">
    <h3>Full symbol table</h3>
    <table>
      <thead><tr><th>Rank</th><th>Group</th><th>Symbol</th><th>Price</th><th>Raw slope</th><th>Accel</th><th>LS trend</th><th>Group trend</th><th>Signal</th><th>Strategy</th><th>Buy hold</th><th>Excess</th><th>Max drawdown</th><th>Trades</th><th>Fees</th><th>Sharpe</th><th>Score</th></tr></thead>
      <tbody>
      {% for r in rows %}
        <tr>
          <td>{{ loop.index }}</td><td>{{ r.group }}</td><td><strong>{{ r.symbol }}</strong></td><td>{{ "%.2f"|format(r.price) }}</td><td>{{ "%.4f"|format(r.slope) }}</td><td>{{ "%.4f"|format(r.accel) }}</td><td>{{ "%.4f"|format(100 * r.ls_trend_pct) }}%</td><td>{{ "%.4f"|format(100 * r.group_trend_pct) }}%</td><td class="{% if r.signal == 'enter_long' %}good{% elif r.signal == 'exit_long' %}bad{% else %}hold{% endif %}">{{ r.signal }}</td>
          <td class="{% if r.strategy_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(r.strategy_return_pct) }}%</td><td class="{% if r.buy_hold_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(r.buy_hold_return_pct) }}%</td><td class="{% if r.excess_return_pct >= 0 %}good{% else %}bad{% endif %}">{{ "%.2f"|format(r.excess_return_pct) }}%</td><td class="bad">{{ "%.2f"|format(r.max_drawdown_pct) }}%</td><td>{{ r.trade_count }}</td><td>{{ "%.2f"|format(r.total_fees) }}</td><td>{{ "%.2f"|format(r.sharpe) }}</td><td>{{ "%.4f"|format(r.score) }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>

  <div class="grid">
  {% for p in plot_cards %}
    <div class="panel card"><h3>{{ p.group }}</h3><img src="/plots/{{ p.plot_file }}"><p class="small">Joint Kalman filter, signal markers, and equity curves for {{ p.symbols|join(", ") }}.</p></div>
  {% endfor %}
  </div>
</div>
</body>
</html>
"""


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

        response = requests.get(url, headers=HEADERS, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        bars = payload.get("bars", {}).get(symbol, [])
        all_bars.extend(bars)
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    return all_bars


def cache_file_for_symbol(symbol, timeframe, days):
    safe_symbol = symbol.replace("/", "_").replace("\\", "_")
    safe_timeframe = timeframe.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe_symbol}_{safe_timeframe}_{days}.json"


def read_bars_from_disk_cache(symbol, timeframe, days):
    cache_file = cache_file_for_symbol(symbol, timeframe, days)
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        cached_at = float(payload.get("cached_at", 0.0))
        if time.time() - cached_at > CACHE_TTL_SECONDS:
            return None
        return payload.get("bars", [])
    except Exception as e:
        print(f"Could not read cache for {symbol}: {e}")
        return None


def write_bars_to_disk_cache(symbol, timeframe, days, bars):
    cache_file = cache_file_for_symbol(symbol, timeframe, days)
    payload = {"symbol": symbol, "timeframe": timeframe, "days": days, "cached_at": time.time(), "bars": bars}
    try:
        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception as e:
        print(f"Could not write cache for {symbol}: {e}")


def bars_to_dict(bars):
    out = {}
    for bar in bars:
        day = bar["t"][:10]
        out[day] = float(bar["c"])
    return out


def get_all_unique_symbols():
    symbols = set()
    for group_symbols in GROUPS.values():
        symbols.update(group_symbols)
    return sorted(symbols)


def get_cached_bars(symbol, timeframe="1Day", days=90):
    key = (symbol, timeframe, days)
    now = time.time()

    if key in DATA_CACHE:
        cached_at, bars = DATA_CACHE[key]
        if now - cached_at < CACHE_TTL_SECONDS:
            return bars

    disk_bars = read_bars_from_disk_cache(symbol, timeframe, days)
    if disk_bars is not None:
        DATA_CACHE[key] = (now, disk_bars)
        return disk_bars

    bars = get_historical_bars_one_symbol(symbol, timeframe=timeframe, days=days)
    DATA_CACHE[key] = (now, bars)
    write_bars_to_disk_cache(symbol, timeframe, days, bars)
    return bars


def fetch_all_price_maps(timeframe="1Day", days=90):
    symbols = get_all_unique_symbols()
    price_maps = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(get_cached_bars, symbol, timeframe, days): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                bars = future.result()
            except Exception as e:
                print(f"Could not fetch {symbol}: {e}")
                continue
            if bars:
                price_maps[symbol] = bars_to_dict(bars)

    return price_maps


def load_aligned_group_from_maps(symbols, price_maps):
    if any(symbol not in price_maps for symbol in symbols):
        return [], np.empty((0, len(symbols)))
    common_dates = sorted(set.intersection(*(set(price_maps[s].keys()) for s in symbols)))
    if not common_dates:
        return [], np.empty((0, len(symbols)))
    prices = np.array([[price_maps[s][d] for s in symbols] for d in common_dates], dtype=float)
    return common_dates, prices


def make_F(n_assets):
    F = np.eye(3 * n_assets)
    for i in range(n_assets):
        level_idx = 3 * i
        slope_idx = 3 * i + 1
        accel_idx = 3 * i + 2
        F[level_idx, slope_idx] = 1.0
        F[level_idx, accel_idx] = 0.5
        F[slope_idx, accel_idx] = 1.0
    return F


def make_H(n_assets):
    H = np.zeros((n_assets, 3 * n_assets))
    for i in range(n_assets):
        H[i, 3 * i] = 1.0
    return H


def make_Q(n_assets):
    Q = np.zeros((3 * n_assets, 3 * n_assets))
    for i in range(n_assets):
        level_idx = 3 * i
        slope_idx = 3 * i + 1
        accel_idx = 3 * i + 2
        Q[level_idx, level_idx] = Q_LEVEL
        Q[slope_idx, slope_idx] = Q_SLOPE
        Q[accel_idx, accel_idx] = Q_ACCEL
    for i in range(n_assets):
        for j in range(n_assets):
            if i == j:
                continue
            Q[3 * i, 3 * j] = CROSS_RHO * Q_LEVEL
            Q[3 * i + 1, 3 * j + 1] = CROSS_RHO * Q_SLOPE
            Q[3 * i + 2, 3 * j + 2] = CROSS_RHO * Q_ACCEL
    return Q


def make_R(n_assets):
    R = np.full((n_assets, n_assets), CROSS_RHO * R_MEAS)
    np.fill_diagonal(R, R_MEAS)
    return R


def kalman_predict(x, P, F, Q):
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def kalman_update(x_pred, P_pred, z, H, R):
    y = z - H @ x_pred
    S = H @ P_pred @ H.T + R
    K = np.linalg.solve(S, H @ P_pred).T
    x_new = x_pred + K @ y
    I = np.eye(P_pred.shape[0])
    P_new = (I - K @ H) @ P_pred
    return x_new, P_new, y


def project_future(x, F, H, steps):
    future = []
    xf = x.copy()
    for _ in range(steps):
        xf = F @ xf
        future.append(H @ xf)
    return np.array(future)


def rolling_qr_trend_pct(values, window=TREND_WINDOW):
    if len(values) < window:
        return 0.0
    y = np.array(values[-window:], dtype=float)
    baseline = float(np.mean(y))
    if baseline == 0.0:
        return 0.0
    t = np.arange(window, dtype=float)
    t = t - np.mean(t)
    y_centered = y - np.mean(y)
    A = np.column_stack([np.ones(window), t])
    _, slope = np.linalg.lstsq(A, y_centered, rcond=None)[0]
    return float(slope / baseline)


def group_log_return_trend_pct(price_history, window=GROUP_TREND_WINDOW):
    if price_history.shape[0] < window:
        return 0.0
    recent = np.array(price_history[-window:], dtype=float)
    if np.any(recent <= 0):
        return 0.0
    log_returns = np.diff(np.log(recent), axis=0)
    equal_weight_group_returns = np.mean(log_returns, axis=1)
    smoothing_window = min(GROUP_RETURN_SMOOTHING_WINDOW, len(equal_weight_group_returns))
    return float(np.mean(equal_weight_group_returns[-smoothing_window:]))


def signal_from_features(price, level, ls_trend_pct, group_trend_pct, accel, params=None):
    if params is None:
        params = {
            "enter_trend_pct": ENTER_TREND_PCT,
            "exit_trend_pct": EXIT_TREND_PCT,
            "enter_group_trend_pct": ENTER_GROUP_TREND_PCT,
            "trailing_stop_pct": TRAILING_STOP_PCT,
        }
    if level == 0.0:
        return "hold"
    gap_pct = (price - level) / level
    strong_uptrend = (
        ls_trend_pct > params["enter_trend_pct"]
        and group_trend_pct > params["enter_group_trend_pct"]
        and gap_pct > ENTER_GAP_PCT
    )
    early_recovery = accel > EARLY_RECOVERY_ACCEL and ls_trend_pct > 0.0 and group_trend_pct > 0.0 and gap_pct > -0.01
    bullish_regime = ls_trend_pct > BULLISH_HOLD_TREND_PCT and group_trend_pct > BULLISH_HOLD_GROUP_TREND_PCT
    strong_downtrend = ls_trend_pct < params["exit_trend_pct"] or (gap_pct < EXIT_GAP_PCT and not bullish_regime)
    if strong_uptrend or early_recovery:
        return "enter_long"
    if strong_downtrend:
        return "exit_long"
    return "hold"


def backtest_long_cash_strategy(prices, levels, accels, ls_trends_pct, group_trends_pct, params=None, starting_cash=STARTING_CASH):
    if params is None:
        params = {
            "enter_trend_pct": ENTER_TREND_PCT,
            "exit_trend_pct": EXIT_TREND_PCT,
            "enter_group_trend_pct": ENTER_GROUP_TREND_PCT,
            "trailing_stop_pct": TRAILING_STOP_PCT,
        }

    cash = starting_cash
    shares = 0.0
    in_position = False
    entry_price = None
    peak_price_since_entry = None
    equity_curve = []
    buy_markers = []
    sell_markers = []
    total_fees = 0.0
    trade_count = 0

    for i, price in enumerate(prices):
        signal = signal_from_features(price, levels[i], ls_trends_pct[i], group_trends_pct[i], accels[i], params=params)
        if in_position and entry_price is not None:
            peak_price_since_entry = max(peak_price_since_entry, price)
            open_trade_return = price / entry_price - 1.0
            trailing_return = price / peak_price_since_entry - 1.0
            if open_trade_return <= STOP_LOSS_PCT or trailing_return <= params["trailing_stop_pct"]:
                signal = "exit_long"

        if signal == "enter_long" and not in_position:
            position_cash = cash * MAX_POSITION_FRACTION
            idle_cash = cash - position_cash
            execution_price = price * (1.0 + SLIPPAGE_RATE)
            fee = position_cash * TRADE_FEE_RATE
            spendable_cash = position_cash - fee
            shares = spendable_cash / execution_price
            cash = idle_cash
            in_position = True
            entry_price = execution_price
            peak_price_since_entry = price
            total_fees += fee
            trade_count += 1
            buy_markers.append((i, price))
        elif signal == "exit_long" and in_position:
            execution_price = price * (1.0 - SLIPPAGE_RATE)
            gross_cash = shares * execution_price
            fee = gross_cash * TRADE_FEE_RATE
            cash += gross_cash - fee
            shares = 0.0
            in_position = False
            entry_price = None
            peak_price_since_entry = None
            total_fees += fee
            trade_count += 1
            sell_markers.append((i, price))

        equity_curve.append(cash + shares * price)

    equity_array = np.array(equity_curve, dtype=float)
    final_equity = float(equity_array[-1])
    strategy_return_pct = 100.0 * (final_equity / starting_cash - 1.0)
    buy_hold_final = starting_cash * (prices[-1] / prices[0])
    buy_hold_return_pct = 100.0 * (buy_hold_final / starting_cash - 1.0)
    excess_return_pct = strategy_return_pct - buy_hold_return_pct
    running_peak = np.maximum.accumulate(equity_array)
    drawdowns = 100.0 * (equity_array / running_peak - 1.0)
    max_drawdown_pct = float(drawdowns.min())
    daily_returns = np.diff(equity_array) / equity_array[:-1]
    sharpe = float(np.sqrt(252.0) * np.mean(daily_returns) / np.std(daily_returns)) if len(daily_returns) > 2 and np.std(daily_returns) > 0.0 else 0.0

    return {
        "final_equity": final_equity,
        "strategy_return_pct": float(strategy_return_pct),
        "buy_hold_return_pct": float(buy_hold_return_pct),
        "excess_return_pct": float(excess_return_pct),
        "max_drawdown_pct": max_drawdown_pct,
        "trade_count": trade_count,
        "total_fees": float(total_fees),
        "sharpe": sharpe,
        "equity_curve": equity_curve,
        "buy_markers": buy_markers,
        "sell_markers": sell_markers,
    }


def score_backtest_result(backtest):
    return backtest["excess_return_pct"] + 0.5 * backtest["sharpe"] + 0.3 * backtest["max_drawdown_pct"]


def compute_group_features(prices):
    n = prices.shape[1]
    F = make_F(n)
    H = make_H(n)
    Q = make_Q(n)
    R = make_R(n)
    x = np.zeros(3 * n)
    for i in range(n):
        x[3 * i] = prices[0, i]
    P = np.eye(3 * n) * 10.0
    levels = []
    slopes = []
    accels = []
    for row in prices:
        x_pred, P_pred = kalman_predict(x, P, F, Q)
        x, P, _ = kalman_update(x_pred, P_pred, row, H, R)
        levels.append([x[3 * i] for i in range(n)])
        slopes.append([x[3 * i + 1] for i in range(n)])
        accels.append([x[3 * i + 2] for i in range(n)])
    levels = np.array(levels)
    slopes = np.array(slopes)
    accels = np.array(accels)
    ls_trends_pct = np.zeros_like(levels)
    group_trends_pct = np.zeros(prices.shape[0])
    for t in range(prices.shape[0]):
        group_trends_pct[t] = group_log_return_trend_pct(prices[:t + 1], window=GROUP_TREND_WINDOW)
        for i in range(n):
            ls_trends_pct[t, i] = rolling_qr_trend_pct(levels[:t + 1, i], window=TREND_WINDOW)
    return levels, slopes, accels, ls_trends_pct, group_trends_pct


def replay_group(group_name, symbols, dates, prices, future_steps=5):
    n = len(symbols)
    F = make_F(n)
    H = make_H(n)
    levels, slopes, accels, ls_trends_pct, group_trends_pct = compute_group_features(prices)
    x = np.zeros(3 * n)
    for i in range(n):
        x[3 * i] = levels[-1, i]
        x[3 * i + 1] = slopes[-1, i]
        x[3 * i + 2] = accels[-1, i]
    future = project_future(x, F, H, future_steps)
    backtests = []
    rows = []
    for i, symbol in enumerate(symbols):
        price = prices[-1, i]
        level = levels[-1, i]
        slope = slopes[-1, i]
        accel = accels[-1, i]
        backtest = backtest_long_cash_strategy(prices[:, i], levels[:, i], accels[:, i], ls_trends_pct[:, i], group_trends_pct)
        backtests.append(backtest)
        score = score_backtest_result(backtest)
        rows.append({
            "group": group_name,
            "symbol": symbol,
            "price": price,
            "level": level,
            "slope": slope,
            "accel": accel,
            "innovation": 0.0,
            "score": score,
            "signal": signal_from_features(price, level, ls_trends_pct[-1, i], group_trends_pct[-1], accel),
            "ls_trend_pct": ls_trends_pct[-1, i],
            "group_trend_pct": group_trends_pct[-1],
            "future_levels": future[:, i].tolist(),
            "strategy_return_pct": backtest["strategy_return_pct"],
            "buy_hold_return_pct": backtest["buy_hold_return_pct"],
            "excess_return_pct": backtest["excess_return_pct"],
            "max_drawdown_pct": backtest["max_drawdown_pct"],
            "trade_count": backtest["trade_count"],
            "total_fees": backtest["total_fees"],
            "sharpe": backtest["sharpe"],
        })
    return {
        "group": group_name,
        "symbols": symbols,
        "dates": dates,
        "prices": prices,
        "levels": levels,
        "slopes": slopes,
        "accels": accels,
        "ls_trends_pct": ls_trends_pct,
        "group_trends_pct": group_trends_pct,
        "future": future,
        "backtests": backtests,
        "rows": rows,
    }


def tune_params_on_window(prices, levels, accels, ls_trends_pct, group_trends_pct, asset_index):
    best_params = PARAMETER_GRID[0]
    best_score = -float("inf")
    for params in PARAMETER_GRID:
        result = backtest_long_cash_strategy(prices[:, asset_index], levels[:, asset_index], accels[:, asset_index], ls_trends_pct[:, asset_index], group_trends_pct, params=params)
        score = score_backtest_result(result)
        if score > best_score:
            best_score = score
            best_params = params
    return best_params, best_score


def run_walk_forward_for_group_symbol(group_name, symbols, dates, prices, symbol, train_days=WALK_TRAIN_DAYS, test_days=WALK_TEST_DAYS):
    if symbol not in symbols:
        return None
    asset_index = symbols.index(symbol)
    total_bars = prices.shape[0]
    if total_bars < train_days + test_days:
        return None
    stitched_strategy_equity = []
    stitched_buy_hold_equity = []
    stitched_dates = []
    segments = []
    current_cash = STARTING_CASH
    buy_hold_start_price = None
    start = 0
    while start + train_days + test_days <= total_bars:
        train_slice = slice(start, start + train_days)
        test_slice = slice(start + train_days, start + train_days + test_days)
        train_prices = prices[train_slice]
        train_levels, _, train_accels, train_ls_trends_pct, train_group_trends_pct = compute_group_features(train_prices)
        chosen_params, train_score = tune_params_on_window(train_prices, train_levels, train_accels, train_ls_trends_pct, train_group_trends_pct, asset_index)
        combined_prices = prices[start:start + train_days + test_days]
        combined_levels, _, combined_accels, combined_ls_trends_pct, combined_group_trends_pct = compute_group_features(combined_prices)
        offset = train_days
        test_prices = combined_prices[offset:offset + test_days, asset_index]
        test_levels = combined_levels[offset:offset + test_days, asset_index]
        test_accels = combined_accels[offset:offset + test_days, asset_index]
        test_ls_trends_pct = combined_ls_trends_pct[offset:offset + test_days, asset_index]
        test_group_trends_pct = combined_group_trends_pct[offset:offset + test_days]
        test_result = backtest_long_cash_strategy(test_prices, test_levels, test_accels, test_ls_trends_pct, test_group_trends_pct, params=chosen_params, starting_cash=current_cash)
        if buy_hold_start_price is None:
            buy_hold_start_price = test_prices[0]
        stitched_strategy_equity.extend(test_result["equity_curve"])
        stitched_buy_hold_equity.extend((STARTING_CASH * (test_prices / buy_hold_start_price)).tolist())
        stitched_dates.extend(dates[test_slice])
        current_cash = test_result["final_equity"]
        segments.append({
            "train_start": dates[train_slice][0],
            "train_end": dates[train_slice][-1],
            "test_start": dates[test_slice][0],
            "test_end": dates[test_slice][-1],
            "params": chosen_params,
            "train_score": float(train_score),
            "test_strategy_return_pct": test_result["strategy_return_pct"],
            "test_buy_hold_return_pct": test_result["buy_hold_return_pct"],
            "test_excess_return_pct": test_result["excess_return_pct"],
        })
        start += test_days
    if not stitched_strategy_equity:
        return None
    return {"group": group_name, "symbol": symbol, "train_days": train_days, "test_days": test_days, "dates": stitched_dates, "strategy_equity": stitched_strategy_equity, "buy_hold_equity": stitched_buy_hold_equity, "segments": segments}


def max_drawdown_pct_from_equity(equity_curve):
    equity = np.array(equity_curve, dtype=float)
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    drawdowns = 100.0 * (equity / peak - 1.0)
    return float(drawdowns.min())
def zscore(values):
    values = np.asarray(values, dtype=float)
    std = float(np.std(values))
    if std < 1e-12:
        return np.zeros_like(values)
    return (values - np.mean(values)) / std


def inverse_volatility_weights(prices_window, selected_indices):
    selected_indices = np.array(selected_indices, dtype=int)
    if len(selected_indices) == 0:
        return np.array([], dtype=float)

    selected_prices = prices_window[:, selected_indices]
    log_returns = np.diff(np.log(selected_prices), axis=0)
    vol = np.std(log_returns, axis=0)

    inv_vol = 1.0 / np.maximum(vol, 1e-6)
    return inv_vol / np.sum(inv_vol)


def turnover_fraction(previous_weights, selected_indices, new_weights):
    new_map = {int(idx): float(weight) for idx, weight in zip(selected_indices, new_weights)}
    all_keys = set(previous_weights.keys()) | set(new_map.keys())
    return float(sum(abs(new_map.get(key, 0.0) - previous_weights.get(key, 0.0)) for key in all_keys))


def weights_to_map(selected_indices, weights):
    return {int(idx): float(weight) for idx, weight in zip(selected_indices, weights)}

def build_common_universe_price_matrix(price_maps, min_symbols=8):
    symbols = sorted(price_maps.keys())
    if len(symbols) < min_symbols:
        return [], [], np.empty((0, 0))
    common_dates = sorted(set.intersection(*(set(price_maps[s].keys()) for s in symbols)))
    if not common_dates:
        return [], [], np.empty((0, 0))
    prices = np.array([[price_maps[s][d] for s in symbols] for d in common_dates], dtype=float)
    valid_columns = np.all(np.isfinite(prices), axis=0) & np.all(prices > 0, axis=0)
    symbols = [s for s, keep in zip(symbols, valid_columns) if keep]
    prices = prices[:, valid_columns]
    if len(symbols) < min_symbols:
        return [], [], np.empty((0, 0))
    return symbols, common_dates, prices


def rank_by_simple_momentum(prices_window, symbols, top_n=ROTATION_TOP_N):
    returns = prices_window[-1] / prices_window[0] - 1.0
    daily_returns = np.diff(np.log(prices_window), axis=0)
    vol = np.std(daily_returns, axis=0)
    scores = zscore(returns) - 0.5 * zscore(vol)
    order = np.argsort(scores)[::-1]
    return [symbols[i] for i in order[:top_n]], order[:top_n]


def rank_by_kalman_features(prices_window, symbols, top_n=ROTATION_TOP_N):
    trend_values = []
    accel_values = []
    vol_values = []

    for i, _symbol in enumerate(symbols):
        series = prices_window[:, i].reshape(-1, 1)
        levels, _, accels, ls_trends_pct, _ = compute_group_features(series)

        daily_returns = np.diff(np.log(series[:, 0]))
        vol = float(np.std(daily_returns)) if len(daily_returns) else 0.0

        level = float(levels[-1, 0])
        accel_pct = float(accels[-1, 0] / level) if level != 0.0 else 0.0
        trend_pct = float(ls_trends_pct[-1, 0])

        trend_values.append(trend_pct)
        accel_values.append(accel_pct)
        vol_values.append(vol)

    scores = (
        3.0 * zscore(trend_values)
        + 2.0 * zscore(accel_values)
        - 1.0 * zscore(vol_values)
    )

    order = np.argsort(scores)[::-1]
    return [symbols[i] for i in order[:top_n]], order[:top_n]

def wavelet_features(price_series, wavelet="db4", level=3):
    prices = np.asarray(price_series, dtype=float)
    if len(prices) < 32 or np.any(prices <= 0):
        return 0.0, 0.0, 1.0

    log_price = np.log(prices)
    max_level = pywt.dwt_max_level(len(log_price), pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level)
    if level < 1:
        return 0.0, 0.0, 1.0

    coeffs = pywt.wavedec(log_price, wavelet, mode="symmetric", level=level)

    detail_energy = sum(float(np.sum(c ** 2)) for c in coeffs[1:])
    total_energy = sum(float(np.sum(c ** 2)) for c in coeffs)
    noise_ratio = detail_energy / total_energy if total_energy > 0 else 1.0

    denoised_coeffs = [c.copy() for c in coeffs]
    if len(denoised_coeffs) >= 2:
        denoised_coeffs[-1] = np.zeros_like(denoised_coeffs[-1])
    if len(denoised_coeffs) >= 3:
        denoised_coeffs[-2] = np.zeros_like(denoised_coeffs[-2])

    smooth = pywt.waverec(denoised_coeffs, wavelet, mode="symmetric")[:len(log_price)]
    slow_trend = float(smooth[-1] - smooth[0])
    lookback = min(30, len(smooth))
    medium_trend = float(smooth[-1] - smooth[-lookback])

    return slow_trend, medium_trend, noise_ratio


def rank_by_wavelet_momentum(prices_window, symbols, top_n=ROTATION_TOP_N):
    slow_values = []
    medium_values = []
    noise_values = []

    for i, _symbol in enumerate(symbols):
        slow_trend, medium_trend, noise_ratio = wavelet_features(prices_window[:, i])

        slow_values.append(slow_trend)
        medium_values.append(medium_trend)
        noise_values.append(noise_ratio)

    scores = (
        1.5 * zscore(slow_values)
        + 1.0 * zscore(medium_values)
        - 1.0 * zscore(noise_values)
    )

    order = np.argsort(scores)[::-1]
    return [symbols[i] for i in order[:top_n]], order[:top_n]

def advance_weighted_portfolio(current_equity, segment_prices, selected_indices, weights, previous_weights):
    selected_indices = np.array(selected_indices, dtype=int)
    weights = np.array(weights, dtype=float)

    if len(selected_indices) == 0:
        return [current_equity] * segment_prices.shape[0], current_equity, previous_weights, 0.0

    turnover = turnover_fraction(previous_weights, selected_indices, weights)
    cost = current_equity * turnover * TURNOVER_COST_RATE
    equity_after_cost = current_equity - cost

    start_prices = segment_prices[0, selected_indices]
    relative = segment_prices[:, selected_indices] / start_prices
    segment_equity = equity_after_cost * (relative @ weights)

    new_weights = weights_to_map(selected_indices, weights)
    return segment_equity.tolist(), float(segment_equity[-1]), new_weights, float(cost)

def run_rotation_comparison(price_maps, train_days=WALK_TRAIN_DAYS, test_days=WALK_TEST_DAYS, top_n=ROTATION_TOP_N):
    symbols, dates, prices = build_common_universe_price_matrix(price_maps)
    if prices.shape[0] < train_days + test_days or prices.shape[1] < top_n:
        return None

    equal_weight_equity = []
    momentum_equity = []
    kalman_equity = []
    wavelet_equity = []
    rotation_events = []

    equal_cash = STARTING_CASH
    momentum_cash = STARTING_CASH
    kalman_cash = STARTING_CASH
    wavelet_cash = STARTING_CASH

    previous_momentum_symbols = set()
    previous_kalman_symbols = set()
    previous_wavelet_symbols = set()

    previous_equal_weights = {}
    previous_momentum_weights = {}
    previous_kalman_weights = {}
    previous_wavelet_weights = {}

    total_equal_cost = 0.0
    total_momentum_cost = 0.0
    total_kalman_cost = 0.0
    total_wavelet_cost = 0.0

    start = 0
    while start + train_days + test_days <= prices.shape[0]:
        train_slice = slice(start, start + train_days)
        test_slice = slice(start + train_days, start + train_days + test_days)

        train_prices = prices[train_slice]
        test_prices = prices[test_slice]

        momentum_selected, momentum_indices = rank_by_simple_momentum(train_prices, symbols, top_n=top_n)
        kalman_selected, kalman_indices = rank_by_kalman_features(train_prices, symbols, top_n=top_n)
        wavelet_selected, wavelet_indices = rank_by_wavelet_momentum(train_prices, symbols, top_n=top_n)

        all_indices = np.arange(prices.shape[1])
        equal_weights = np.full(len(all_indices), 1.0 / len(all_indices))
        momentum_weights = inverse_volatility_weights(train_prices, momentum_indices)
        kalman_weights = inverse_volatility_weights(train_prices, kalman_indices)
        wavelet_weights = inverse_volatility_weights(train_prices, wavelet_indices)

        current_momentum_symbols = set(momentum_selected)
        current_kalman_symbols = set(kalman_selected)
        current_wavelet_symbols = set(wavelet_selected)

        rotation_events.append({
            "x": len(equal_weight_equity),
            "test_start": dates[start + train_days],
            "test_end": dates[start + train_days + test_days - 1],

            "momentum_holds": momentum_selected,
            "momentum_weights": [round(float(w), 4) for w in momentum_weights],
            "momentum_buys": sorted(current_momentum_symbols - previous_momentum_symbols),
            "momentum_sells": sorted(previous_momentum_symbols - current_momentum_symbols),

            "kalman_holds": kalman_selected,
            "kalman_weights": [round(float(w), 4) for w in kalman_weights],
            "kalman_buys": sorted(current_kalman_symbols - previous_kalman_symbols),
            "kalman_sells": sorted(previous_kalman_symbols - current_kalman_symbols),

            "wavelet_holds": wavelet_selected,
            "wavelet_weights": [round(float(w), 4) for w in wavelet_weights],
            "wavelet_buys": sorted(current_wavelet_symbols - previous_wavelet_symbols),
            "wavelet_sells": sorted(previous_wavelet_symbols - current_wavelet_symbols),
        })

        previous_momentum_symbols = current_momentum_symbols
        previous_kalman_symbols = current_kalman_symbols
        previous_wavelet_symbols = current_wavelet_symbols

        eq_segment, equal_cash, previous_equal_weights, equal_cost = advance_weighted_portfolio(
            equal_cash,
            test_prices,
            all_indices,
            equal_weights,
            previous_equal_weights,
        )

        mom_segment, momentum_cash, previous_momentum_weights, momentum_cost = advance_weighted_portfolio(
            momentum_cash,
            test_prices,
            momentum_indices,
            momentum_weights,
            previous_momentum_weights,
        )

        kal_segment, kalman_cash, previous_kalman_weights, kalman_cost = advance_weighted_portfolio(
            kalman_cash,
            test_prices,
            kalman_indices,
            kalman_weights,
            previous_kalman_weights,
        )

        wav_segment, wavelet_cash, previous_wavelet_weights, wavelet_cost = advance_weighted_portfolio(
            wavelet_cash,
            test_prices,
            wavelet_indices,
            wavelet_weights,
            previous_wavelet_weights,
        )

        total_equal_cost += equal_cost
        total_momentum_cost += momentum_cost
        total_kalman_cost += kalman_cost
        total_wavelet_cost += wavelet_cost

        equal_weight_equity.extend(eq_segment)
        momentum_equity.extend(mom_segment)
        kalman_equity.extend(kal_segment)
        wavelet_equity.extend(wav_segment)

        start += test_days

    if not equal_weight_equity:
        return None

    summary = {
        "equal_weight_final": float(equal_weight_equity[-1]),
        "momentum_final": float(momentum_equity[-1]),
        "kalman_final": float(kalman_equity[-1]),
        "wavelet_final": float(wavelet_equity[-1]),

        "equal_weight_return_pct": 100.0 * (equal_weight_equity[-1] / STARTING_CASH - 1.0),
        "momentum_return_pct": 100.0 * (momentum_equity[-1] / STARTING_CASH - 1.0),
        "kalman_return_pct": 100.0 * (kalman_equity[-1] / STARTING_CASH - 1.0),
        "wavelet_return_pct": 100.0 * (wavelet_equity[-1] / STARTING_CASH - 1.0),

        "equal_weight_max_drawdown_pct": max_drawdown_pct_from_equity(equal_weight_equity),
        "momentum_max_drawdown_pct": max_drawdown_pct_from_equity(momentum_equity),
        "kalman_max_drawdown_pct": max_drawdown_pct_from_equity(kalman_equity),
        "wavelet_max_drawdown_pct": max_drawdown_pct_from_equity(wavelet_equity),

        "equal_weight_total_cost": total_equal_cost,
        "momentum_total_cost": total_momentum_cost,
        "kalman_total_cost": total_kalman_cost,
        "wavelet_total_cost": total_wavelet_cost,
    }

    return {
        "symbols": symbols,
        "dates": dates,
        "top_n": top_n,
        "equal_weight_equity": equal_weight_equity,
        "momentum_equity": momentum_equity,
        "kalman_equity": kalman_equity,
        "wavelet_equity": wavelet_equity,
        "rotation_events": rotation_events,
        "summary": summary,
    }

def save_rotation_plot(rotation_result):
    x = list(range(len(rotation_result["equal_weight_equity"])))
    fig, axes = plt.subplots(4, 1, figsize=(15, 14), sharex=True)

    plot_specs = [
        ("Equal-weight buy hold", rotation_result["equal_weight_equity"], None),
        ("Simple momentum rotation", rotation_result["momentum_equity"], "momentum"),
        ("Kalman-feature rotation", rotation_result["kalman_equity"], "kalman"),
        ("Wavelet momentum rotation", rotation_result["wavelet_equity"], "wavelet"),
    ]

    for ax, (title, equity_curve, strategy_key) in zip(axes, plot_specs):
        ax.plot(x, equity_curve, label=title)
        ax.set_title(title)
        ax.legend(loc="upper left")

        if strategy_key is None:
            continue

        for event in rotation_result["rotation_events"]:
            event_x = event["x"]
            if event_x >= len(equity_curve):
                continue
            equity_y = equity_curve[event_x]
            holds = ",".join(event[f"{strategy_key}_holds"])
            buys = ",".join(event[f"{strategy_key}_buys"]) or "none"
            sells = ",".join(event[f"{strategy_key}_sells"]) or "none"
            label = f"Hold: {holds}\nBuy: {buys}\nSell: {sells}"
            ax.axvline(event_x, linestyle="--", alpha=0.35)
            ax.scatter([event_x], [equity_y], marker="o")
            ax.annotate(label, (event_x, equity_y), textcoords="offset points", xytext=(6, 8), fontsize=7)

    axes[-1].set_xlabel("Out-of-sample trading bars")
    fig.tight_layout()
    filename = f"rotation_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = PLOTS_DIR / filename
    fig.savefig(filepath, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return filename


def save_walk_forward_plot(walk_result):
    x = list(range(len(walk_result["strategy_equity"])))
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, walk_result["strategy_equity"], label="Walk-forward strategy")
    ax.plot(x, walk_result["buy_hold_equity"], label="Buy and hold")
    ax.set_title(f"Walk-forward validation / {walk_result['group']} / {walk_result['symbol']}")
    ax.legend()
    fig.tight_layout()
    filename = f"walk_forward_{walk_result['symbol'].lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = PLOTS_DIR / filename
    fig.savefig(filepath, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return filename


def find_group_for_symbol(symbol, group_results):
    for group_result in group_results:
        if symbol in group_result["symbols"]:
            return group_result
    return None


def save_group_plot(group_result, future_steps=5):
    symbols = group_result["symbols"]
    prices = group_result["prices"]
    levels = group_result["levels"]
    slopes = group_result["slopes"]
    accels = group_result["accels"]
    ls_trends_pct = group_result["ls_trends_pct"]
    group_trends_pct = group_result["group_trends_pct"]
    future = group_result["future"]
    backtests = group_result["backtests"]
    x_hist = list(range(prices.shape[0]))
    x_future = list(range(prices.shape[0], prices.shape[0] + future_steps))
    fig, axes = plt.subplots(len(symbols), 3, figsize=(18, 4 * len(symbols)), squeeze=False)
    for i, symbol in enumerate(symbols):
        ax1 = axes[i][0]
        ax2 = axes[i][1]
        ax3 = axes[i][2]
        backtest = backtests[i]
        ax1.plot(x_hist, prices[:, i], label="Close")
        ax1.plot(x_hist, levels[:, i], label="Joint Kalman level")
        ax1.plot([x_hist[-1]] + x_future, [levels[-1, i]] + future[:, i].tolist(), label=f"{future_steps}-bar forecast")
        if backtest["buy_markers"]:
            bx, by = zip(*backtest["buy_markers"])
            ax1.scatter(bx, by, marker="^", label="Buy")
        if backtest["sell_markers"]:
            sx, sy = zip(*backtest["sell_markers"])
            ax1.scatter(sx, sy, marker="v", label="Sell")
        ax1.axvline(x_hist[-1], linestyle="--")
        ax1.set_title(f"{group_result['group']} / {symbol}")
        ax1.legend()
        ax2.plot(x_hist, slopes[:, i], label="Raw Kalman slope")
        ax2.plot(x_hist, accels[:, i], label="Raw Kalman acceleration")
        ax2.plot(x_hist, 100 * ls_trends_pct[:, i], label="LS trend %")
        ax2.plot(x_hist, 100 * group_trends_pct, label="Group log-return trend %")
        ax2.axhline(0.0, linestyle="--")
        ax2.set_title(f"{symbol} trend signals")
        ax2.legend()
        buy_hold_curve = STARTING_CASH * (prices[:, i] / prices[0, i])
        ax3.plot(x_hist, backtest["equity_curve"], label="Strategy equity")
        ax3.plot(x_hist, buy_hold_curve, label="Buy and hold equity")
        ax3.set_title(f"{symbol} simulated equity")
        ax3.legend()
    fig.tight_layout()
    safe_name = group_result["group"].lower().replace(" ", "_")
    filename = f"group_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = PLOTS_DIR / filename
    fig.savefig(filepath, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return filename


def run_portfolio_research_candidates(group_results):
    candidates = []
    seen = set()
    for group_result in group_results:
        for i, symbol in enumerate(group_result["symbols"]):
            if symbol in seen:
                continue
            seen.add(symbol)
            backtest = group_result["backtests"][i]
            score = score_backtest_result(backtest)
            candidates.append({
                "group": group_result["group"],
                "symbol": symbol,
                "score": score,
                "strategy_return_pct": backtest["strategy_return_pct"],
                "buy_hold_return_pct": backtest["buy_hold_return_pct"],
                "excess_return_pct": backtest["excess_return_pct"],
                "max_drawdown_pct": backtest["max_drawdown_pct"],
                "trade_count": backtest["trade_count"],
                "total_fees": backtest["total_fees"],
                "sharpe": backtest["sharpe"],
            })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:10]


@app.route("/")
def index():
    days = int(request.args.get("days", REPLAY_DAYS))
    future_steps = int(request.args.get("future_steps", FUTURE_STEPS))
    top_n = int(request.args.get("top_n", 20))
    plot_n = int(request.args.get("plot_n", 3))
    walk_symbol = request.args.get("walk_symbol", "NVDA").upper().strip()
    timeframe = request.args.get("timeframe", TIMEFRAME_REPLAY)

    price_maps = fetch_all_price_maps(timeframe=timeframe, days=days)
    group_results = []
    rows = []
    for group_name, symbols in GROUPS.items():
        try:
            dates, prices = load_aligned_group_from_maps(symbols, price_maps)
            if len(dates) < 10:
                print(f"Skipping {group_name}: not enough aligned data")
                continue
            group_result = replay_group(group_name, symbols, dates, prices, future_steps=future_steps)
            group_results.append(group_result)
            rows.extend(group_result["rows"])
        except Exception as e:
            print(f"group scan error for {group_name}: {e}")
    rows.sort(key=lambda r: r["score"], reverse=True)
    candidates = run_portfolio_research_candidates(group_results)
    rows = rows[:top_n]

    walk_forward = None
    walk_group = find_group_for_symbol(walk_symbol, group_results)
    if walk_group is not None:
        walk_forward = run_walk_forward_for_group_symbol(walk_group["group"], walk_group["symbols"], walk_group["dates"], walk_group["prices"], walk_symbol)
        if walk_forward is not None:
            walk_forward["plot_file"] = save_walk_forward_plot(walk_forward)

    rotation = run_rotation_comparison(price_maps, top_n=ROTATION_TOP_N)
    if rotation is not None:
        rotation["plot_file"] = save_rotation_plot(rotation)

    plot_cards = []
    for group_result in group_results[:plot_n]:
        plot_file = save_group_plot(group_result, future_steps=future_steps)
        plot_cards.append({"group": group_result["group"], "symbols": group_result["symbols"], "plot_file": plot_file})

    return render_template_string(
        HTML,
        rows=rows,
        candidates=candidates,
        plot_cards=plot_cards,
        days=days,
        future_steps=future_steps,
        top_n=top_n,
        plot_n=plot_n,
        walk_symbol=walk_symbol,
        walk_forward=walk_forward,
        rotation=rotation,
        timeframe=timeframe,
        cache_hours=CACHE_TTL_SECONDS // 3600,
    )


@app.route("/plots/<path:filename>")
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "mode": "kalman_vs_momentum_research_dashboard",
        "plots_dir": str(PLOTS_DIR.resolve()),
        "cache_dir": str(CACHE_DIR.resolve()),
        "memory_cache_items": len(DATA_CACHE),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    })


if __name__ == "__main__":
    print("Starting multidimensional Kalman backtest dashboard on http://0.0.0.0:8000")
    print(f"Plots will be saved under {PLOTS_DIR.resolve()}")
    print(f"Market data cache will be saved under {CACHE_DIR.resolve()}")
    app.run(host="0.0.0.0", port=8000, debug=False)
