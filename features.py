import numpy as np


def zscore(values):
    values = np.asarray(values, dtype=float)
    std = float(np.std(values))

    if std < 1e-12:
        return np.zeros_like(values)

    return (values - np.mean(values)) / std


def simple_return(prices):
    prices = np.asarray(prices, dtype=float)

    if len(prices) < 2 or prices[0] <= 0:
        return 0.0

    return float(prices[-1] / prices[0] - 1.0)


def log_returns(prices):
    prices = np.asarray(prices, dtype=float)

    if len(prices) < 2 or np.any(prices <= 0):
        return np.array([], dtype=float)

    return np.diff(np.log(prices))


def realized_volatility(prices):
    returns = log_returns(prices)

    if len(returns) == 0:
        return 0.0

    return float(np.std(returns))


def rolling_trend_pct(prices, window=20):
    prices = np.asarray(prices, dtype=float)

    if len(prices) < window:
        return 0.0

    y = prices[-window:]

    if np.any(y <= 0):
        return 0.0

    baseline = float(np.mean(y))

    if baseline <= 0:
        return 0.0

    x = np.arange(window, dtype=float)
    x = x - np.mean(x)
    y_centered = y - np.mean(y)

    design = np.column_stack([np.ones(window), x])
    _, slope = np.linalg.lstsq(design, y_centered, rcond=None)[0]

    return float(slope / baseline)


def max_drawdown_pct(equity_curve):
    equity = np.asarray(equity_curve, dtype=float)

    if len(equity) == 0:
        return 0.0

    peak = np.maximum.accumulate(equity)
    drawdowns = equity / peak - 1.0

    return float(100.0 * np.min(drawdowns))


def annualized_sharpe(equity_curve, periods_per_year=252):
    equity = np.asarray(equity_curve, dtype=float)

    if len(equity) < 3:
        return 0.0

    returns = np.diff(equity) / equity[:-1]
    std = float(np.std(returns))

    if std < 1e-12:
        return 0.0

    return float(np.sqrt(periods_per_year) * np.mean(returns) / std)


def total_return_pct(equity_curve):
    equity = np.asarray(equity_curve, dtype=float)

    if len(equity) == 0 or equity[0] <= 0:
        return 0.0

    return float(100.0 * (equity[-1] / equity[0] - 1.0))