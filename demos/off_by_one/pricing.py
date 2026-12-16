def calculate_bulk_total(quantity: int, unit_price: float) -> float:
    """Apply a 10% bulk discount starting at 10 items, or 20% starting at 50 items."""
    if quantity <= 0:
        raise ValueError("Quantity must be positive")

    # Intentional off-by-one bugs: uses '>' instead of '>=' on discount thresholds
    discount = 0.0
    if quantity > 50:
        discount = 0.20
    elif quantity > 10:
        discount = 0.10

    return round(quantity * unit_price * (1.0 - discount), 2)


def get_page_items(items: list[str], page: int, page_size: int) -> list[str]:
    """Return 1-indexed page slice of items."""
    if page < 1 or page_size < 1:
        raise ValueError("Page and page_size must be at least 1")
    start = (page - 1) * page_size
    return items[start : start + page_size]
