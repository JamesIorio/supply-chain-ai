from __future__ import annotations


def derive_transaction_features(
    quantity: int,
    product_price: float,
    discount_rate: float,
) -> dict[str, float]:
    sales = quantity * product_price
    discount = sales * discount_rate

    return {
        "Order Item Discount Rate": discount_rate,
        "Order Item Discount": discount,
        "Order Item Total": sales - discount,
        "Sales": sales,
        "order_value": sales,
    }
