import os
import time

import pytest

from backend.backtest_data_pipeline.rate_limiter import (LockHeld, ProcessLock, RateLimitGuard, TokenBucket,
                                                         is_rate_limit_error)


class FakeTime:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_token_bucket_enforces_rate():
    ft = FakeTime()
    bucket = TokenBucket(requests_per_minute=30, burst=2, clock=ft.clock, sleep=ft.sleep)
    for _ in range(12):
        bucket.acquire()
    # 2 free (burst) + 10 more at 2 s each = 20 s
    assert ft.t == pytest.approx(20.0, abs=0.01)


def test_token_bucket_counts_each_symbol_request():
    ft = FakeTime()
    bucket = TokenBucket(requests_per_minute=60, burst=5, clock=ft.clock, sleep=ft.sleep)
    bucket.acquire(5)          # burst covers the first chunk
    assert ft.t == 0
    bucket.acquire(5)          # second chunk must wait 5 s at 1 req/s
    assert ft.t == pytest.approx(5.0, abs=0.01)


def test_rate_limit_detection():
    assert is_rate_limit_error("YFRateLimitError('Too Many Requests. Rate limited. Try after a while.')")
    assert is_rate_limit_error(Exception("HTTP Error 429"))
    assert not is_rate_limit_error("possibly delisted; no price data found")


def test_guard_backoff_grows_and_breaker_trips():
    ft = FakeTime()
    guard = RateLimitGuard(backoff_base=10, backoff_max=100, breaker_threshold=3, breaker_pause=1000, sleep=ft.sleep)
    w0 = guard.on_rate_limit(0)
    w1 = guard.on_rate_limit(1)
    assert 10 <= w0 <= 12.5 and 20 <= w1 <= 25          # exponential + <=25% jitter
    w2 = guard.on_rate_limit(2)                          # third consecutive hit -> circuit breaker
    assert w2 == 1000 and guard.breaker_trips == 1
    guard.on_success()
    assert guard.consecutive_hits == 0
    assert guard.backoff_seconds(10) <= 125              # capped at max (+ jitter)


def test_process_lock_is_exclusive_and_recovers_stale(tmp_path):
    path = tmp_path / "dl.lock"
    with ProcessLock(path):
        with pytest.raises(LockHeld):
            ProcessLock(path).acquire()
    assert not path.exists()
    # stale lock (older than threshold) is taken over
    path.write_text("{}")
    old = time.time() - 3 * 3600
    os.utime(path, (old, old))
    lock = ProcessLock(path, stale_hours=1)
    lock.acquire()
    lock.release()
