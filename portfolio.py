import numpy as np


DEFAULT_CONFIG = {
    "top_n": 3,
    "max_position_weight": 0.40,
    "min_score": 0.0,
    "cash_symbol": "CASH",
    "target_gross_exposure": 0.85,
    "volatility_lookback": 30,
    "turnover_threshold": 0.02,
}


def zscore(values):
    values = np.asarray(values, dtype=float)
    std = float(np.std(values))
    if std < 1e-12:
        return np.zeros_like(values)
    return (values - np.mean(values)) / std


def compute_momentum_scores(price_history):
    """
    price_history:
        dict[str, list[float] | np.ndarray]

    Returns:
        dict[str, float]
    """
    symbols = []
    returns = []
    volatility = []

    for symbol, prices in price_history.items():
        prices = np.asarray(prices, dtype=float)

        if len(prices) < 31 or np.any(prices <= 0):
            continue

        log_returns = np.diff(np.log(prices))
        total_return = prices[-1] / prices[0] - 1.0
        vol = float(np.std(log_returns))

        symbols.append(symbol)
        returns.append(total_return)
        volatility.append(vol)

    if not symbols:
        return {}

    score_values = zscore(returns) - 0.5 * zscore(volatility)

    return {
        symbol: float(score)
        for symbol, score in zip(symbols, score_values)
    }


def select_symbols(scores, top_n=3, min_score=0.0):
    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    selected = [
        symbol
        for symbol, score in ranked
        if score >= min_score
    ]

    return selected[:top_n]


def compute_inverse_volatility_weights(
    price_history,
    selected_symbols,
    target_gross_exposure=0.85,
    max_position_weight=0.40,
    volatility_lookback=30,
):
    if not selected_symbols:
        return {}

    vols = {}

    for symbol in selected_symbols:
        prices = np.asarray(price_history[symbol], dtype=float)
        prices = prices[-volatility_lookback:]

        if len(prices) < 2 or np.any(prices <= 0):
            continue

        log_returns = np.diff(np.log(prices))
        vol = float(np.std(log_returns))
        vols[symbol] = max(vol, 1e-6)

    if not vols:
        return {}

    inv_vol = {
        symbol: 1.0 / vol
        for symbol, vol in vols.items()
    }

    total_inv_vol = sum(inv_vol.values())

    raw_weights = {
        symbol: target_gross_exposure * value / total_inv_vol
        for symbol, value in inv_vol.items()
    }

    capped_weights = {
        symbol: min(weight, max_position_weight)
        for symbol, weight in raw_weights.items()
    }

    total_weight = sum(capped_weights.values())

    if total_weight <= target_gross_exposure and total_weight > 0:
        return capped_weights

    return {
        symbol: target_gross_exposure * weight / total_weight
        for symbol, weight in capped_weights.items()
    }


def add_cash_weight(weights, cash_symbol="CASH"):
    invested = sum(weights.values())
    cash_weight = max(0.0, 1.0 - invested)

    output = dict(weights)
    output[cash_symbol] = cash_weight

    return output


def diff_current_vs_target(
    current_weights,
    target_weights,
    turnover_threshold=0.02,
):
    """
    Returns desired weight changes.

    Positive delta means buy/increase.
    Negative delta means sell/decrease.
    """
    orders = {}

    all_symbols = set(current_weights) | set(target_weights)

    for symbol in sorted(all_symbols):
        if symbol == "CASH":
            continue

        current = float(current_weights.get(symbol, 0.0))
        target = float(target_weights.get(symbol, 0.0))
        delta = target - current

        if abs(delta) >= turnover_threshold:
            orders[symbol] = {
                "current_weight": current,
                "target_weight": target,
                "delta_weight": delta,
                "side": "buy" if delta > 0 else "sell",
            }

    return orders


def decide_target_portfolio(
    price_history,
    current_weights=None,
    config=None,
):
    """
    Main daily decision function.

    This is the function the daily backtest and future broker/API layer should call.
    """
    if current_weights is None:
        current_weights = {}

    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    scores = compute_momentum_scores(price_history)

    selected_symbols = select_symbols(
        scores,
        top_n=cfg["top_n"],
        min_score=cfg["min_score"],
    )

    invested_weights = compute_inverse_volatility_weights(
        price_history,
        selected_symbols,
        target_gross_exposure=cfg["target_gross_exposure"],
        max_position_weight=cfg["max_position_weight"],
        volatility_lookback=cfg["volatility_lookback"],
    )

    target_weights = add_cash_weight(
        invested_weights,
        cash_symbol=cfg["cash_symbol"],
    )

    orders = diff_current_vs_target(
        current_weights,
        target_weights,
        turnover_threshold=cfg["turnover_threshold"],
    )

    return {
        "scores": scores,
        "selected_symbols": selected_symbols,
        "target_weights": target_weights,
        "orders": orders,
    }