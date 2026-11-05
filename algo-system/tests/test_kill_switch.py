from backend.risk.kill_switch import KillSwitch


def test_starts_untripped():
    ks = KillSwitch()
    assert ks.tripped is False and ks.reason == ""


def test_trip_sets_tripped_and_reason():
    ks = KillSwitch()
    ks.trip("daily loss limit")
    assert ks.tripped is True and ks.reason == "daily loss limit"


def test_second_trip_keeps_the_first_reason():
    ks = KillSwitch()
    ks.trip("daily loss limit")
    ks.trip("max consecutive losses")
    assert ks.reason == "daily loss limit"


def test_reset_clears_tripped_and_reason():
    ks = KillSwitch()
    ks.trip("daily loss limit")
    ks.reset()
    assert ks.tripped is False and ks.reason == ""
