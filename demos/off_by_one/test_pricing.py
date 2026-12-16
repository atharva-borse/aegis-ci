import pytest
from pricing import calculate_bulk_total, get_page_items


def test_no_discount():
    assert calculate_bulk_total(5, 10.0) == 50.0


def test_ten_percent_threshold_exact():
    # Expected 10% discount starting at exactly 10 items (10 * 10 * 0.9 = 90.0)
    assert calculate_bulk_total(10, 10.0) == 90.0


def test_twenty_percent_threshold_exact():
    # Expected 20% discount starting at exactly 50 items (50 * 10 * 0.8 = 400.0)
    assert calculate_bulk_total(50, 10.0) == 400.0


def test_pagination_first_page():
    assert get_page_items(["a", "b", "c", "d"], page=1, page_size=2) == ["a", "b"]


def test_invalid_quantity():
    with pytest.raises(ValueError):
        calculate_bulk_total(0, 10.0)
