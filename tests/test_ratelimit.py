from __future__ import annotations

from enterprise_rag.api.ratelimit import SlidingWindowRateLimiter


def test_allows_up_to_limit_then_blocks_with_retry_after():
    now = [0.0]
    rl = SlidingWindowRateLimiter(limit=3, window_seconds=60, clock=lambda: now[0])
    assert [rl.allow("k")[0] for _ in range(3)] == [True, True, True]
    allowed, retry = rl.allow("k")
    assert not allowed and 0 < retry <= 60


def test_window_slides_and_keys_are_independent():
    now = [0.0]
    rl = SlidingWindowRateLimiter(limit=1, window_seconds=10, clock=lambda: now[0])
    assert rl.allow("a")[0] and not rl.allow("a")[0]
    assert rl.allow("b")[0]  # different key, own window
    now[0] = 10.0
    assert rl.allow("a")[0]  # old hit expired


def test_zero_limit_disables_limiting():
    rl = SlidingWindowRateLimiter(limit=0)
    assert all(rl.allow("k")[0] for _ in range(1000))
