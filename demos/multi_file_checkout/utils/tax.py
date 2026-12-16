def calculate_tax(amount: float, tax_rate: float = 0.08) -> float:
    """Compute sales tax for a non-negative taxable amount."""
    if amount <= 0:
        return 0.0
    return round(amount * tax_rate, 2)
