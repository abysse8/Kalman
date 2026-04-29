def weights_to_dollar_targets(account_equity, target_weights):
    return {
        symbol: float(account_equity) * float(weight)
        for symbol, weight in target_weights.items()
        if symbol != "CASH"
    }


def current_positions_to_dollars(positions):
    """
    positions example:

    {
        "AMD": {
            "market_value": 250.0,
            "qty": 2.5,
        },
        "NVDA": {
            "market_value": 300.0,
            "qty": 0.3,
        },
    }
    """
    return {
        symbol: float(position.get("market_value", 0.0))
        for symbol, position in positions.items()
    }


def generate_dollar_orders(
    account_equity,
    current_positions,
    target_weights,
    minimum_order_dollars=10.0,
):
    target_dollars = weights_to_dollar_targets(account_equity, target_weights)
    current_dollars = current_positions_to_dollars(current_positions)

    all_symbols = set(target_dollars) | set(current_dollars)

    orders = []

    for symbol in sorted(all_symbols):
        current_value = current_dollars.get(symbol, 0.0)
        target_value = target_dollars.get(symbol, 0.0)
        delta = target_value - current_value

        if abs(delta) < minimum_order_dollars:
            continue

        orders.append({
            "symbol": symbol,
            "side": "buy" if delta > 0 else "sell",
            "dollar_amount": abs(delta),
            "current_value": current_value,
            "target_value": target_value,
            "delta": delta,
        })

    return orders


def estimate_share_orders(dollar_orders, latest_prices):
    share_orders = []

    for order in dollar_orders:
        symbol = order["symbol"]

        if symbol not in latest_prices:
            continue

        price = float(latest_prices[symbol])

        if price <= 0:
            continue

        quantity = order["dollar_amount"] / price

        share_orders.append({
            **order,
            "estimated_price": price,
            "estimated_quantity": quantity,
        })

    return share_orders


def print_order_preview(orders):
    if not orders:
        print("No orders required.")
        return

    for order in orders:
        print(
            f"{order['side'].upper()} {order['symbol']} "
            f"${order['dollar_amount']:.2f}"
        )