PROMO_PERCENTAGES = {
    "SAVE10": 10,
    "SAVE20": 20,
}


def calculate_discount(
    subtotal: float,
    promo_code: str | None = None,
    total_items: int = 0,
) -> float:
    """Compute the dollar discount for a cart subtotal.

    Rules:
    - If subtotal <= 0, return 0.0.
    - Supported promo codes (case-insensitive, stripped):
      'SAVE10' -> 10% off, 'SAVE20' -> 20% off.
      Unknown non-empty promo codes must raise ValueError.
    - Volume bonus: if total_items >= 5, add an extra 5% discount.
    - Total discount rate is capped at 25% of subtotal.
    """
    if subtotal <= 0:
        return 0.0

    percentage = 0
    if promo_code:
        # Intentional bugs:
        # 1) Unknown promo codes silently return 0 instead of raising ValueError.
        # 2) Forgets to divide percentage by 100.0 when computing discount dollars.
        percentage += PROMO_PERCENTAGES.get(promo_code.strip().upper(), 0)

    if total_items >= 5:
        percentage += 5

    percentage = min(percentage, 25)
    return round(subtotal * percentage, 2)
