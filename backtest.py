import numpy as np

from data import DEFAULT_UNIVERSE, fetch_aligned_price_history, matrix_to_history_dict
from features import annualized_sharpe, max_drawdown_pct, total_return_pct
from portfolio import decide_target_portfolio


STARTING_EQUITY = 1000.0
TRADE_COST_RATE = 0.0015


def normalize_weights(weights):
    clean = {
        symbol: float(weight)
        for symbol, weight in weights.items()
        if abs(float(weight)) > 1e-12
    }

    total = sum(clean.values())

    if total <= 0:
        return {"CASH": 1.0}

    return {
        symbol: weight / total
        for symbol, weight in clean.items()
    }


def drift_weights(current_weights, symbols, previous_prices, current_prices):
    if not current_weights:
        return {"CASH": 1.0}

    dollar_values = {}

    for symbol, weight in current_weights.items():
        if symbol == "CASH":
            dollar_values[symbol] = weight
            continue

        if symbol not in symbols:
            continue

        index = symbols.index(symbol)

        if previous_prices[index] <= 0:
            continue

        asset_return = current_prices[index] / previous_prices[index]
        dollar_values[symbol] = weight * asset_return

    return normalize_weights(dollar_values)


def turnover_fraction(current_weights, target_weights):
    all_symbols = set(current_weights) | set(target_weights)

    return float(
        sum(
            abs(float(target_weights.get(symbol, 0.0)) - float(current_weights.get(symbol, 0.0)))
            for symbol in all_symbols
            if symbol != "CASH"
        )
    )


def run_daily_backtest(
    symbols,
    dates,
    prices,
    lookback=90,
    starting_equity=STARTING_EQUITY,
    trade_cost_rate=TRADE_COST_RATE,
    config=None,
):
    if prices.shape[0] <= lookback + 1:
        raise ValueError("Not enough rows for requested lookback")

    equity = float(starting_equity)
    current_weights = {"CASH": 1.0}

    equity_curve = []
    weight_history = []
    decision_history = []
    trade_log = []

    for t in range(lookback, prices.shape[0]):
        price_history = matrix_to_history_dict(symbols, prices, t)

        decision = decide_target_portfolio(
            price_history=price_history,
            current_weights=current_weights,
            config=config,
        )

        target_weights = decision["target_weights"]

        turnover = turnover_fraction(current_weights, target_weights)
        trade_cost = equity * turnover * trade_cost_rate
        equity -= trade_cost

        if decision["orders"]:
            trade_log.append({
                "date": dates[t],
                "equity_before_next_bar": equity,
                "turnover": turnover,
                "trade_cost": trade_cost,
                "orders": decision["orders"],
                "target_weights": target_weights,
            })

        current_weights = target_weights

        equity_curve.append(equity)
        weight_history.append(current_weights)
        decision_history.append(decision)

        if t < prices.shape[0] - 1:
            previous_prices = prices[t]
            next_prices = prices[t + 1]

            next_weights = drift_weights(
                current_weights=current_weights,
                symbols=symbols,
                previous_prices=previous_prices,
                current_prices=next_prices,
            )

            portfolio_return = 0.0

            for symbol, weight in current_weights.items():
                if symbol == "CASH":
                    portfolio_return += weight
                    continue

                index = symbols.index(symbol)
                portfolio_return += weight * (next_prices[index] / previous_prices[index])

            equity *= portfolio_return
            current_weights = next_weights

    return {
        "symbols": symbols,
        "dates": dates[lookback:],
        "equity_curve": equity_curve,
        "weight_history": weight_history,
        "decision_history": decision_history,
        "trade_log": trade_log,
        "summary": {
            "starting_equity": starting_equity,
            "final_equity": float(equity_curve[-1]) if equity_curve else starting_equity,
            "total_return_pct": total_return_pct(equity_curve),
            "max_drawdown_pct": max_drawdown_pct(equity_curve),
            "sharpe": annualized_sharpe(equity_curve),
            "trade_count": len(trade_log),
            "total_trade_cost": float(sum(item["trade_cost"] for item in trade_log)),
        },
    }


def run_default_backtest(
    symbols=None,
    timeframe="1Day",
    days=365,
    lookback=90,
    config=None,
):
    if symbols is None:
        symbols = DEFAULT_UNIVERSE

    aligned_symbols, dates, prices = fetch_aligned_price_history(
        symbols=symbols,
        timeframe=timeframe,
        days=days,
        min_symbols=3,
    )

    if prices.size == 0:
        raise RuntimeError("No aligned price data available")

    return run_daily_backtest(
        symbols=aligned_symbols,
        dates=dates,
        prices=prices,
        lookback=lookback,
        config=config,
    )


if __name__ == "__main__":
    result = run_default_backtest()

    print("Daily portfolio backtest summary")
    print("--------------------------------")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print()
    print("Recent trades")
    print("-------------")
    for trade in result["trade_log"][-10:]:
        print(trade)