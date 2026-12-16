from dataclasses import dataclass, field


@dataclass
class CartItem:
    """Single line item in a shopping cart."""

    name: str
    unit_price: float
    quantity: int = 1


@dataclass
class Cart:
    """Shopping cart holding CartItem entries."""

    items: list[CartItem] = field(default_factory=list)

    def subtotal(self) -> float:
        return round(
            sum(item.unit_price * item.quantity for item in self.items),
            2,
        )

    def total_quantity(self) -> int:
        return sum(item.quantity for item in self.items)
