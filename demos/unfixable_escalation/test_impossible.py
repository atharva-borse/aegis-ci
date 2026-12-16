from impossible import get_status


def test_health_status_ok():
    val = get_status("auth")
    assert type(val) is str
    assert val == "OK"


def test_health_status_contradiction():
    # Contradictory assertion on a single return value so no valid fix exists
    val = get_status("auth")
    assert type(val) is str
    assert val == "OK" and val == "ERROR"
