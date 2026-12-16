def add(a: float, b: float) -> float:
    return a + b


def subtract(a: float, b: float) -> float:
    return a - b


def multiply(a: float, b: float) -> float:
    return a * b


def divide(a: float, b: float) -> float:
    """Divide a by b, raising ValueError('Cannot divide by zero') if b == 0."""
    # Intentional bug: missing zero-division validation
    return a / b
