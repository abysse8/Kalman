import os
import time
import math
import requests
from datetime import datetime, timedelta, timezone
import matplotlib.pyplot as plt

API_KEY = os.environ["APCA_API_KEY_ID"]
API_SECRET = os.environ["APCA_API_SECRET_KEY"]

PAPER_BASE = "https://paper-api.alpaca.markets"
DATA_BASE = "https://data.alpaca.markets"

SYMBOLS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "ORCL", "QCOM", "INTC", "ADBE", "CSCO",
    "MU", "PLTR", "UBER", "SHOP", "PYPL", "SQ", "ARM", "SNOW",
    "SPY", "QQQ", "IWM", "XLF", "XLK", "SMH", "IFX", "TSM", "ASML",
    "RHM", "SND"
]

TIMEFRAME_LIVE = "1Min"
TIMEFRAME_REPLAY = "1Day"
REPLAY_DAYS = 90
POLL_SECONDS = 15
STALE_SECONDS = 180

Q_LEVEL = 0.8
Q_SLOPE = 0.03
R = 4.0

SLOPE_ENTRY_THRESHOLD = 0.03
SLOPE_EXIT_THRESHOLD = -0.01
LEVEL_GAP_ENTRY = 0.10

HEADERS = {
    "APCA-API-KEY-ID": API_KEY,
    "APCA-API-SECRET-KEY": API_SECRET,
}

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

    if slope > SLOPE_ENTRY_THRESHOLD and gap > LEVEL_GAP_ENTRY:
        return "enter_long"

    if slope < SLOPE_EXIT_THRESHOLD or gap < 0.0:
        return "exit_long"

    return "hold"

def get_latest_bars(symbols):
    url = f"{DATA_BASE}/v2/stocks/bars/latest"
    params = {
        "symbols": ",".join(symbols),
        "feed": "iex",
    }
    r = requests.get(url, headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    return r.json()["bars"]

def get_historical_bars_one_symbol(symbol, timeframe="1Day", days=90):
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

def replay_symbol(symbol, bars):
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

    last_innovation = 0.0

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
        last_innovation = innovation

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

    return {
        "symbol": symbol,
        "price": price,
        "level": level,
        "slope": slope,
        "innovation": innovation,
        "score": score,
        "signal": signal,
        "history": history,
    }

def scan_universe(symbols, timeframe="1Day", days=90):
    results = []

    for symbol in symbols:
        try:
            bars = get_historical_bars_one_symbol(symbol, timeframe=timeframe, days=days)
            result = replay_symbol(symbol, bars)
            if result is not None:
                results.append(result)
        except Exception as e:
            print(f"scan error for {symbol}: {e}")

    results.sort(key=lambda x: x["score"], reverse=True)
    return results

def plot_top_results(results, top_n=6):
    chosen = results[:top_n]
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 2, figsize=(14, 4 * len(chosen)), squeeze=False)

    for i, result in enumerate(chosen):
        h = result["history"]

        ax1 = axes[i][0]
        ax2 = axes[i][1]

        ax1.plot(h["close"], label="Close")
        ax1.plot(h["level"], label="Kalman level")
        ax1.set_title(
            f"{result['symbol']}  score={result['score']:.4f}  signal={result['signal']}"
        )
        ax1.legend()

        ax2.plot(h["slope"], label="Slope")
        ax2.axhline(0.0, linestyle="--")
        ax2.set_title(f"{result['symbol']} slope")
        ax2.legend()

    fig.tight_layout()
    plt.show()

def print_rankings(results, top_n=10):
    print("\nTop ranked candidates right now from this model:\n")
    print(f"{'Rank':<5} {'Symbol':<8} {'Price':<10} {'Level':<10} {'Slope':<10} {'Innov':<10} {'Score':<10} {'Signal':<12}")
    print("-" * 85)

    for i, r in enumerate(results[:top_n], start=1):
        print(
            f"{i:<5} {r['symbol']:<8} "
            f"{r['price']:<10.2f} {r['level']:<10.2f} {r['slope']:<10.4f} "
            f"{r['innovation']:<10.2f} {r['score']:<10.4f} {r['signal']:<12}"
        )

def try_live_then_fallback():
    try:
        latest = get_latest_bars(SYMBOLS)
    except Exception as e:
        print(f"latest bars failed, switching to replay scan: {e}")
        latest = {}

    fresh_count = 0
    now = datetime.now(timezone.utc)

    for symbol, bar in latest.items():
        try:
            ts = datetime.fromisoformat(bar["t"].replace("Z", "+00:00"))
            age = (now - ts).total_seconds()
            if age <= STALE_SECONDS:
                fresh_count += 1
        except Exception:
            pass

    if fresh_count == 0:
        print("No fresh live data. Running historical replay scan instead.")
        results = scan_universe(SYMBOLS, timeframe=TIMEFRAME_REPLAY, days=REPLAY_DAYS)
        print_rankings(results, top_n=12)
        plot_top_results(results, top_n=6)
        return results

    print(f"Fresh live bars detected for {fresh_count} symbols. You can keep the live loop for trading.")
    return []

if __name__ == "__main__":
    results = try_live_then_fallback()