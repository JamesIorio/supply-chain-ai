import pytest

from src.features.dashboard_features import derive_transaction_features


@pytest.mark.parametrize(
    ("quantity", "product_price", "discount_rate", "expected"),
    [
        (
            3,
            20.0,
            0.1,
            {
                "Order Item Discount Rate": 0.1,
                "Order Item Discount": 6.0,
                "Order Item Total": 54.0,
                "Sales": 60.0,
                "order_value": 60.0,
            },
        ),
        (
            2,
            12.5,
            0.0,
            {
                "Order Item Discount Rate": 0.0,
                "Order Item Discount": 0.0,
                "Order Item Total": 25.0,
                "Sales": 25.0,
                "order_value": 25.0,
            },
        ),
    ],
)
def test_derive_transaction_features(
    quantity: int,
    product_price: float,
    discount_rate: float,
    expected: dict[str, float],
) -> None:
    assert derive_transaction_features(
        quantity,
        product_price,
        discount_rate,
    ) == pytest.approx(expected)
