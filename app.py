from data import DEFAULT_UNIVERSE, fetch_aligned_price_history, matrix_to_history_dict
from execution import generate_dollar_orders, print_order_preview
from portfolio import decide_target_portfolio


def latest_prices_from_matrix(symbols, prices):
    return {
        symbol: float(prices[-1, index])
        for index, symbol in enumerate(symbols)
    }


def main():
    symbols, dates, prices = fetch_aligned_price_history(
        symbols=DEFAULT_UNIVERSE,
        timeframe="1Day",
        days=365,
        min_symbols=3,
    )

    if prices.size == 0:
        raise RuntimeError("No price data available")

    price_history = matrix_to_history_dict(
        symbols=symbols,
        prices=prices,
        end_index=prices.shape[0] - 1,
    )

    current_weights = {
        "CASH": 1.0,
    }

    decision = decide_target_portfolio(
        price_history=price_history,
        current_weights=current_weights,
    )

    print()
    print("Daily portfolio decision")
    print("------------------------")
    print(f"Date: {dates[-1]}")
    print(f"Selected symbols: {decision['selected_symbols']}")

    print()
    print("Target weights")
    print("--------------")
    for symbol, weight in decision["target_weights"].items():
        print(f"{symbol}: {100.0 * weight:.2f}%")

    account_equity = 1000.0
    current_positions = {}

    dollar_orders = generate_dollar_orders(
        account_equity=account_equity,
        current_positions=current_positions,
        target_weights=decision["target_weights"],
        minimum_order_dollars=10.0,
    )

    print()
    print("Order preview")
    print("-------------")
    print_order_preview(dollar_orders)


if __name__ == "__main__":
    main()