import pytest
from calculator import add, divide, multiply, subtract


def test_add():
    assert add(4, 6) == 10


def test_subtract():
    assert subtract(10, 3) == 7


def test_multiply():
    assert multiply(3, 5) == 15


def test_divide():
    assert divide(20, 4) == 5


def test_divide_by_zero():
    with pytest.raises(ValueError, match="Cannot divide by zero"):
        divide(10, 0)
