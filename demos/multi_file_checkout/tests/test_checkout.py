import pytest

from models.cart import Cart, CartItem
from services.checkout import calculate_total


def test_checkout_empty_cart():
    cart = Cart()
    assert calculate_total(cart) == 0.0


def test_checkout_no_promo_basic():
    cart = Cart(items=[CartItem(name="Notebook", unit_price=25.0, quantity=2)])
    # Subtotal = 50.0, no discount, 8% tax = 4.0 -> 54.0
    assert calculate_total(cart) == 54.0


def test_checkout_save10_promo():
    cart = Cart(items=[CartItem(name="Keyboard", unit_price=100.0, quantity=1)])
    # Subtotal = 100.0, SAVE10 -> 10.0 off -> taxable 90.0, 8% tax 7.2 -> 97.2
    assert calculate_total(cart, promo_code="SAVE10") == 97.2


def test_checkout_invalid_promo_raises():
    cart = Cart(items=[CartItem(name="Mouse", unit_price=40.0, quantity=1)])
    with pytest.raises(ValueError, match="Unknown promo code"):
        calculate_total(cart, promo_code="BADCODE")
