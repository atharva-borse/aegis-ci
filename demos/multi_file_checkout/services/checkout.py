from models.cart import Cart
from utils.discounts import calculate_discount
from utils.tax import calculate_tax


def calculate_total(
    cart: Cart,
    promo_code: str | None = None,
    tax_rate: float = 0.08,
) -> float:
    """Calculate final checkout total after discounts and sales tax."""
    subtotal = cart.subtotal()
    if subtotal <= 0:
        return 0.0

    discount = calculate_discount(
        subtotal=subtotal,
        promo_code=promo_code,
        total_items=cart.total_quantity(),
    )
    taxable_amount = max(round(subtotal - discount, 2), 0.0)
    tax = calculate_tax(taxable_amount, tax_rate=tax_rate)
    return round(taxable_amount + tax, 2)
