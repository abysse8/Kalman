import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests


API_KEY = os.environ.get("APCA_API_KEY_ID", "")
API_SECRET = os.environ.get("APCA_API_SECRET_KEY", "")
DATA_BASE = "https://data.alpaca.markets"

CACHE_DIR = Path("data_cache")
CACHE_DIR.mkdir(exist_ok=True)

CACHE_TTL_SECONDS = 6 * 60 * 60
MAX_WORKERS = 8

HEADERS = {
    "APCA-API-KEY-ID": API_KEY,
    "APCA-API-SECRET-KEY": API_SECRET,
}


DEFAULT_UNIVERSE = [
    "AMD",
    "NVDA",
    "AVGO",
    "MU",
    "ARM",
    "TSM",
    "AAPL",
    "MSFT",
    "GOOGL",
    "PLTR",
    "SNOW",
    "CRM",
    "AMZN",
    "SHOP",
    "BABA",
    "JD",
    "NIO",
    "TSLA",
    "XPEV",
    "LMT",
    "RKLB",
    "ASTS",
    "SPY",
    "QQQ",
    "IWM",
    "XLK",
    "SMH",
    "PYPL",
    "SQ",
    "COIN",
    "SMCI",
    "APLD",
    "IREN",
    "MSTR",
    "MARA",
    "GME",
    "DJT",
    "UPST",
]


def cache_file_for_symbol(symbol, timeframe, days):
    safe_symbol = symbol.replace("/", "_").replace("\\", "_")
    safe_timeframe = timeframe.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe_symbol}_{safe_timeframe}_{days}.json"


def read_bars_from_disk_cache(symbol, timeframe, days):
    cache_file = cache_file_for_symbol(symbol, timeframe, days)

    if not cache_file.exists():
        return None

    try:
        with cache_file.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        cached_at = float(payload.get("cached_at", 0.0))

        if time.time() - cached_at > CACHE_TTL_SECONDS:
            return None

        return payload.get("bars", [])

    except Exception as error:
        print(f"Could not read cache for {symbol}: {error}")
        return None


def write_bars_to_disk_cache(symbol, timeframe, days, bars):
    cache_file = cache_file_for_symbol(symbol, timeframe, days)

    payload = {
        "symbol": symbol,
        "timeframe": timeframe,
        "days": days,
        "cached_at": time.time(),
        "bars": bars,
    }

    try:
        with cache_file.open("w", encoding="utf-8") as file:
            json.dump(payload, file)

    except Exception as error:
        print(f"Could not write cache for {symbol}: {error}")


def fetch_historical_bars_one_symbol(symbol, timeframe="1Day", days=365):
    if not API_KEY or not API_SECRET:
        raise RuntimeError(
            "Missing Alpaca API environment variables: "
            "APCA_API_KEY_ID and/or APCA_API_SECRET_KEY"
        )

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

        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=30,
        )
        response.raise_for_status()

        payload = response.json()
        bars = payload.get("bars", {}).get(symbol, [])

        all_bars.extend(bars)

        page_token = payload.get("next_page_token")

        if not page_token:
            break

    return all_bars


def get_bars(symbol, timeframe="1Day", days=365, use_cache=True):
    if use_cache:
        cached_bars = read_bars_from_disk_cache(
            symbol=symbol,
            timeframe=timeframe,
            days=days,
        )

        if cached_bars is not None:
            return cached_bars

    bars = fetch_historical_bars_one_symbol(
        symbol=symbol,
        timeframe=timeframe,
        days=days,
    )

    if use_cache:
        write_bars_to_disk_cache(
            symbol=symbol,
            timeframe=timeframe,
            days=days,
            bars=bars,
        )

    return bars


def bars_to_price_series(bars):
    price_by_date = {}

    for bar in bars:
        date = bar["t"][:10]
        price_by_date[date] = float(bar["c"])

    return price_by_date


def fetch_price_maps(symbols, timeframe="1Day", days=365, use_cache=True):
    price_maps = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                get_bars,
                symbol,
                timeframe,
                days,
                use_cache,
            ): symbol
            for symbol in symbols
        }

        for future in as_completed(futures):
            symbol = futures[future]

            try:
                bars = future.result()
            except Exception as error:
                print(f"Could not fetch {symbol}: {error}")
                continue

            if bars:
                price_maps[symbol] = bars_to_price_series(bars)

    return price_maps


def align_price_maps(price_maps, min_symbols=2):
    symbols = sorted(price_maps.keys())

    if len(symbols) < min_symbols:
        return [], [], np.empty((0, 0))

    common_dates = sorted(
        set.intersection(
            *(set(price_maps[symbol].keys()) for symbol in symbols)
        )
    )

    if not common_dates:
        return [], [], np.empty((0, 0))

    prices = np.array(
        [
            [
                price_maps[symbol][date]
                for symbol in symbols
            ]
            for date in common_dates
        ],
        dtype=float,
    )

    valid_columns = (
        np.all(np.isfinite(prices), axis=0)
        & np.all(prices > 0, axis=0)
    )

    symbols = [
        symbol
        for symbol, keep in zip(symbols, valid_columns)
        if keep
    ]

    prices = prices[:, valid_columns]

    if len(symbols) < min_symbols:
        return [], [], np.empty((0, 0))

    return symbols, common_dates, prices


def matrix_to_history_dict(symbols, prices, end_index):
    return {
        symbol: prices[:end_index + 1, index].copy()
        for index, symbol in enumerate(symbols)
    }


def fetch_aligned_price_history(
    symbols=None,
    timeframe="1Day",
    days=365,
    use_cache=True,
    min_symbols=2,
):
    if symbols is None:
        symbols = DEFAULT_UNIVERSE

    price_maps = fetch_price_maps(
        symbols=symbols,
        timeframe=timeframe,
        days=days,
        use_cache=use_cache,
    )

    return align_price_maps(
        price_maps=price_maps,
        min_symbols=min_symbols,
    )