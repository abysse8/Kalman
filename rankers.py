import numpy as np

from app import realized_volatility, simple_return, zscore


def rank_by_momentum(price_history):
    symbols = []
    returns = []
    volatility = []

    for symbol, prices in price_history.items():
        prices = np.asarray(prices, dtype=float)

        if len(prices) < 31 or np.any(prices <= 0):
            continue

        symbols.append(symbol)
        returns.append(simple_return(prices))
        volatility.append(realized_volatility(prices))

    if not symbols:
        return {}

    scores = zscore(returns) - 0.5 * zscore(volatility)

    return {
        symbol: float(score)
        for symbol, score in zip(symbols, scores)
    }


def rank_symbols(price_history, method="momentum"):
    if method == "momentum":
        return rank_by_momentum(price_history)

    raise ValueError(f"Unknown ranking method: {method}")


def top_symbols(scores, top_n=3, min_score=0.0):
    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        symbol
        for symbol, score in ranked
        if score >= min_score
    ][:top_n]