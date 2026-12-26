"""Unit tests for the quota ledger and circuit breaker."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import mongomock
import pytest

from youtube_radar.db import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    QUOTA_LIMITS,
    CircuitBreaker,
    QuotaEntry,
    QuotaExceededError,
    QuotaLedger,
    UnknownProviderError,
    ensure_indexes,
    ensure_utc,
)

T0 = datetime(2026, 12, 26, 10, 15, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> datetime:
        self.now = self.now + timedelta(**kwargs)
        return self.now

    def set(self, value: datetime) -> datetime:
        self.now = value
        return self.now


@pytest.fixture()
def db():
    client = mongomock.MongoClient()
    database = client["youtube_radar_quota_test"]
    ensure_indexes(database)
    return database


# ---------------------------------------------------------------------------
# Quota ledger
# ---------------------------------------------------------------------------


def test_quota_limits_match_spec():
    assert QUOTA_LIMITS == {
        "youtube_search": {"day": 100},
        "youtube_batch_stats": {"day": 10_000},
        "youtube_other": {"day": 10_000},
        "monid": {"hour": 50, "day": 200},
    }


def test_quota_ledger_requires_backing_collection():
    with pytest.raises(ValueError):
        QuotaLedger()
    with pytest.raises(TypeError):
        QuotaLedger(object())


def test_initial_remaining_and_can_consume(db):
    clock = FakeClock()
    ledger = QuotaLedger(db, clock=clock)

    assert ledger.remaining("youtube_search") == 100
    assert ledger.remaining("youtube_batch_stats") == 10_000
    assert ledger.remaining("youtube_other") == 10_000
    assert ledger.remaining("monid") == 50  # min(hour=50, day=200)
    assert ledger.can_consume("youtube_search") is True
    assert ledger.can_consume("youtube_search", cost=100) is True
    assert ledger.can_consume("youtube_search", cost=101) is False
    assert ledger.can_consume("monid", cost=51) is False


def test_consume_decrements_remaining_and_persists_ledger(db):
    clock = FakeClock()
    ledger = QuotaLedger(db, clock=clock)

    assert ledger.consume("youtube_search", cost=1) is None
    assert ledger.remaining("youtube_search") == 99
    ledger.consume("youtube_search", cost=9)
    assert ledger.remaining("youtube_search") == 90

    ledger.consume("youtube_batch_stats", cost=50)
    assert ledger.remaining("youtube_batch_stats") == 9_950
    ledger.consume("youtube_other", cost=7)
    assert ledger.remaining("youtube_other") == 9_993

    docs = list(db.quota_ledger.find({"provider": "youtube_search"}))
    assert len(docs) == 1
    assert docs[0]["used"] == 10
    assert docs[0]["limit"] == 100
    assert docs[0]["window"] == "day"
    # mongomock strips tzinfo when storing; normalise before comparing.
    assert ensure_utc(docs[0]["window_start"]) == datetime(
        2026, 12, 26, 0, 0, 0, tzinfo=timezone.utc
    )

    entries = ledger.entries("youtube_search")
    assert len(entries) == 1
    assert isinstance(entries[0], QuotaEntry)
    assert entries[0].used == 10
    assert entries[0].remaining == 90


def test_exhausting_quota_blocks_and_raises(db):
    clock = FakeClock()
    ledger = QuotaLedger(db, clock=clock)

    ledger.consume("youtube_search", cost=100)
    assert ledger.remaining("youtube_search") == 0
    assert ledger.can_consume("youtube_search") is False

    with pytest.raises(QuotaExceededError) as exc_info:
        ledger.consume("youtube_search", cost=1)
    assert exc_info.value.provider == "youtube_search"
    assert exc_info.value.cost == 1
    assert exc_info.value.remaining == 0
    # Failed consume must not increment usage.
    assert ledger.remaining("youtube_search") == 0
    assert db.quota_ledger.find_one({"provider": "youtube_search"})["used"] == 100


def test_cost_zero_and_negative_cost(db):
    clock = FakeClock()
    ledger = QuotaLedger(db, clock=clock)
    assert ledger.can_consume("youtube_search", cost=0) is True
    ledger.consume("youtube_search", cost=0)
    assert ledger.remaining("youtube_search") == 100
    with pytest.raises(ValueError):
        ledger.can_consume("youtube_search", cost=-1)
    with pytest.raises(ValueError):
        ledger.consume("youtube_search", cost=-1)


def test_unknown_provider_raises(db):
    ledger = QuotaLedger(db, clock=FakeClock())
    for method in (
        lambda: ledger.remaining("nope"),
        lambda: ledger.can_consume("nope"),
        lambda: ledger.consume("nope"),
        lambda: ledger.usage("nope"),
    ):
        with pytest.raises(UnknownProviderError):
            method()
    with pytest.raises(ValueError):
        ledger.remaining("nope")


def test_daily_window_resets_at_utc_midnight(db):
    clock = FakeClock(datetime(2026, 12, 26, 23, 59, 0, tzinfo=timezone.utc))
    ledger = QuotaLedger(db, clock=clock)
    ledger.consume("youtube_search", cost=100)
    assert ledger.remaining("youtube_search") == 0

    # One minute later is the next UTC day -> fresh quota.
    clock.advance(minutes=2)
    assert clock.now.day == 27
    assert ledger.remaining("youtube_search") == 100
    assert ledger.can_consume("youtube_search", cost=100) is True

    # The old day's ledger entry is preserved for history.
    assert db.quota_ledger.count_documents({"provider": "youtube_search"}) == 1
    ledger.consume("youtube_search", cost=1)
    assert db.quota_ledger.count_documents({"provider": "youtube_search"}) == 2


def test_monid_hourly_and_daily_windows(db):
    clock = FakeClock(datetime(2026, 12, 26, 10, 15, 0, tzinfo=timezone.utc))
    ledger = QuotaLedger(db, clock=clock)

    # Hour 10: consume the full hourly allowance.
    ledger.consume("monid", cost=50)
    assert ledger.remaining("monid") == 0
    assert ledger.can_consume("monid") is False
    usage = ledger.usage("monid")
    assert usage["hour"]["used"] == 50
    assert usage["hour"]["remaining"] == 0
    assert usage["day"]["used"] == 50
    assert usage["day"]["remaining"] == 150

    # Hour 11: hourly window resets, daily usage carries over.
    clock.advance(hours=1)
    assert ledger.remaining("monid") == 50
    assert ledger.can_consume("monid", cost=50) is True
    ledger.consume("monid", cost=50)
    assert ledger.remaining("monid") == 0

    # Hour 12: another 50 -> 150 daily used, 50 remaining today.
    clock.advance(hours=1)
    assert ledger.remaining("monid") == 50
    ledger.consume("monid", cost=50)
    assert ledger.remaining("monid") == 0

    # Hour 13: hourly window is fresh, but daily allowance is exhausted.
    clock.advance(hours=1)
    usage = ledger.usage("monid")
    assert usage["hour"]["used"] == 0
    assert usage["hour"]["remaining"] == 50
    assert usage["day"]["used"] == 150
    assert usage["day"]["remaining"] == 50
    assert ledger.remaining("monid") == 50
    ledger.consume("monid", cost=50)
    assert ledger.remaining("monid") == 0

    clock.advance(hours=1)
    assert ledger.remaining("monid") == 0
    assert ledger.can_consume("monid") is False
    with pytest.raises(QuotaExceededError):
        ledger.consume("monid")

    # Next day resets both windows.
    clock.set(datetime(2026, 12, 27, 0, 5, 0, tzinfo=timezone.utc))
    assert ledger.remaining("monid") == 50
    assert ledger.can_consume("monid", cost=50) is True


def test_consume_does_not_partially_apply_on_exceed(db):
    clock = FakeClock()
    ledger = QuotaLedger(db, clock=clock)
    ledger.consume("monid", cost=40)
    # Hourly has 10 left, daily has 160 left; cost 20 exceeds hour.
    assert ledger.can_consume("monid", cost=20) is False
    with pytest.raises(QuotaExceededError):
        ledger.consume("monid", cost=20)
    usage = ledger.usage("monid")
    assert usage["hour"]["used"] == 40
    assert usage["day"]["used"] == 40


def test_injectable_collection_and_db_forms(db):
    clock = FakeClock()

    ledger_from_db = QuotaLedger(db, clock=clock)
    ledger_from_collection = QuotaLedger(db.quota_ledger, clock=clock)
    ledger_from_kwarg = QuotaLedger(collection=db.quota_ledger, clock=clock)
    ledger_db_kwarg = QuotaLedger(db=db, clock=clock)

    ledger_from_db.consume("youtube_search", cost=1)
    ledger_from_collection.consume("youtube_search", cost=1)
    ledger_from_kwarg.consume("youtube_search", cost=1)
    ledger_db_kwarg.consume("youtube_search", cost=1)
    assert ledger_from_db.remaining("youtube_search") == 96


def test_reset_clears_ledger(db):
    ledger = QuotaLedger(db, clock=FakeClock())
    ledger.consume("youtube_search", cost=5)
    ledger.consume("monid", cost=3)
    assert ledger.reset("youtube_search") == 1
    assert ledger.remaining("youtube_search") == 100
    assert ledger.remaining("monid") == 47
    assert ledger.reset() == 2
    assert ledger.entries() == []


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------


def test_breaker_closed_until_failure_threshold():
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=3, cooldown_seconds=300, clock=clock
    )

    assert breaker.state("youtube") == CLOSED
    assert breaker.allow_request("youtube") is True
    assert breaker.consecutive_failures("youtube") == 0

    assert breaker.record_failure("youtube") == CLOSED
    assert breaker.consecutive_failures("youtube") == 1
    assert breaker.allow_request("youtube") is True

    assert breaker.record_failure("youtube") == CLOSED
    assert breaker.consecutive_failures("youtube") == 2
    assert breaker.allow_request("youtube") is True

    assert breaker.record_failure("youtube") == OPEN
    assert breaker.consecutive_failures("youtube") == 3
    assert breaker.is_open("youtube") is True
    assert breaker.allow_request("youtube") is False


def test_breaker_half_open_after_cooldown_and_closes_on_success():
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=2, cooldown_seconds=300, clock=clock
    )
    breaker.record_failure("youtube")
    breaker.record_failure("youtube")
    assert breaker.state("youtube") == OPEN
    assert breaker.allow_request("youtube") is False

    # Just before cooldown expiry still open.
    clock.advance(seconds=299)
    assert breaker.state("youtube") == OPEN
    assert breaker.allow_request("youtube") is False

    # After cooldown -> half-open and requests allowed.
    clock.advance(seconds=1)
    assert breaker.state("youtube") == HALF_OPEN
    assert breaker.allow_request("youtube") is True

    # Success closes the breaker and resets failures.
    assert breaker.record_success("youtube") == CLOSED
    assert breaker.state("youtube") == CLOSED
    assert breaker.consecutive_failures("youtube") == 0
    assert breaker.allow_request("youtube") is True
    snap = breaker.snapshot("youtube")
    assert snap["state"] == CLOSED
    assert snap["last_success_at"] == clock.now


def test_breaker_failure_in_half_open_reopens_with_new_cooldown():
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=2, cooldown_seconds=300, clock=clock
    )
    breaker.record_failure("youtube")
    breaker.record_failure("youtube")
    clock.advance(seconds=300)
    assert breaker.state("youtube") == HALF_OPEN

    assert breaker.record_failure("youtube") == OPEN
    assert breaker.allow_request("youtube") is False

    clock.advance(seconds=299)
    assert breaker.state("youtube") == OPEN
    clock.advance(seconds=1)
    assert breaker.state("youtube") == HALF_OPEN
    assert breaker.allow_request("youtube") is True


def test_failures_while_open_do_not_extend_cooldown():
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=2, cooldown_seconds=300, clock=clock
    )
    breaker.record_failure("youtube")
    breaker.record_failure("youtube")
    opened_at = breaker.snapshot("youtube")["opened_at"]

    clock.advance(seconds=100)
    breaker.record_failure("youtube")
    assert breaker.snapshot("youtube")["opened_at"] == opened_at

    # 200 more seconds since the original open time is enough for half-open.
    clock.advance(seconds=200)
    assert breaker.state("youtube") == HALF_OPEN


def test_success_resets_consecutive_failures():
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=3, cooldown_seconds=60, clock=clock
    )
    breaker.record_failure("youtube")
    breaker.record_failure("youtube")
    assert breaker.consecutive_failures("youtube") == 2
    breaker.record_success("youtube")
    assert breaker.consecutive_failures("youtube") == 0
    breaker.record_failure("youtube")
    breaker.record_failure("youtube")
    assert breaker.state("youtube") == CLOSED


def test_breaker_is_per_provider_and_endpoint():
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=2, cooldown_seconds=60, clock=clock
    )
    breaker.record_failure("youtube", "search")
    breaker.record_failure("youtube", "search")
    assert breaker.state("youtube", "search") == OPEN
    assert breaker.allow_request("youtube", "search") is False

    # Different endpoint on the same provider stays closed.
    assert breaker.state("youtube", "batch_stats") == CLOSED
    assert breaker.allow_request("youtube", "batch_stats") is True
    # Different provider stays closed.
    assert breaker.state("monid") == CLOSED
    assert breaker.allow_request("monid") is True


def test_breaker_default_endpoint_alias():
    breaker = CircuitBreaker(failure_threshold=1, clock=FakeClock())
    assert breaker.record_failure("youtube") == OPEN
    assert breaker.state("youtube") == OPEN
    assert breaker.state("youtube", "default") == OPEN
    assert breaker.allow_request("youtube", "default") is False


def test_breaker_reset_and_invalid_parameters():
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker(cooldown_seconds=-1)
    with pytest.raises(ValueError):
        CircuitBreaker(empty_result_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker(empty_result_window_seconds=-1)

    breaker = CircuitBreaker(failure_threshold=1, clock=FakeClock())
    breaker.record_failure("youtube")
    assert breaker.state("youtube") == OPEN
    breaker.reset("youtube")
    assert breaker.state("youtube") == CLOSED
    assert breaker.consecutive_failures("youtube") == 0


# ---------------------------------------------------------------------------
# Empty-result anomaly tracking
# ---------------------------------------------------------------------------


def test_empty_results_flagged_at_threshold():
    clock = FakeClock()
    breaker = CircuitBreaker(
        empty_result_threshold=3,
        empty_result_window_seconds=600,
        clock=clock,
    )

    assert breaker.record_empty_result("youtube", {"keyword": "k1"}) is False
    assert breaker.record_empty_result("youtube", {"keyword": "k2"}) is False
    assert breaker.is_empty_result_flagged("youtube") is False
    assert breaker.anomalies == []

    assert (
        breaker.record_empty_result("youtube", {"keyword": "k3"}) is True
    )
    assert breaker.is_empty_result_flagged("youtube") is True
    assert breaker.empty_result_count("youtube") == 3
    assert len(breaker.anomalies) == 1
    anomaly = breaker.anomalies[0]
    assert anomaly["provider"] == "youtube"
    assert anomaly["context"] == {"keyword": "k3"}
    assert anomaly["count"] == 3
    assert anomaly["window_seconds"] == 600
    assert anomaly["flagged_at"] == clock.now

    # Returning a copy keeps internal anomaly records safe.
    breaker.anomalies.append({"fake": True})
    assert len(breaker.anomalies) == 1


def test_empty_results_window_expires_and_resets():
    clock = FakeClock()
    breaker = CircuitBreaker(
        empty_result_threshold=3,
        empty_result_window_seconds=600,
        clock=clock,
    )
    breaker.record_empty_result("youtube")
    breaker.record_empty_result("youtube")
    assert breaker.is_empty_result_flagged("youtube") is False

    # More than the window later, old empties are pruned.
    clock.advance(seconds=601)
    assert breaker.empty_result_count("youtube") == 0
    assert breaker.record_empty_result("youtube") is False
    assert breaker.is_empty_result_flagged("youtube") is False


def test_non_empty_result_clears_empty_result_streak():
    clock = FakeClock()
    breaker = CircuitBreaker(
        empty_result_threshold=3,
        empty_result_window_seconds=600,
        clock=clock,
    )
    breaker.record_empty_result("youtube")
    breaker.record_empty_result("youtube")
    breaker.record_non_empty_result("youtube")
    assert breaker.empty_result_count("youtube") == 0
    assert breaker.record_empty_result("youtube") is False
    assert breaker.record_empty_result("youtube") is False
    assert breaker.record_empty_result("youtube") is True


def test_observe_results_helper_and_endpoint_isolation():
    clock = FakeClock()
    breaker = CircuitBreaker(
        empty_result_threshold=2,
        empty_result_window_seconds=600,
        clock=clock,
    )

    assert breaker.observe_results("youtube", [{"id": 1}]) is False
    assert (
        breaker.observe_results(
            "youtube", [], {"keyword": "space"}, endpoint="search"
        )
        is False
    )
    assert (
        breaker.observe_results(
            "youtube", [], {"keyword": "space"}, endpoint="search"
        )
        is True
    )
    assert breaker.is_empty_result_flagged("youtube", "search") is True
    assert breaker.is_empty_result_flagged("youtube", "default") is False

    # Non-empty results clear only that endpoint's empty streak.
    assert breaker.observe_results("youtube", [1], endpoint="search") is False
    assert breaker.empty_result_count("youtube", "search") == 0


def test_empty_result_does_not_open_circuit_breaker():
    breaker = CircuitBreaker(
        failure_threshold=2,
        empty_result_threshold=1,
        clock=FakeClock(),
    )
    assert breaker.record_empty_result("youtube", {"keyword": "x"}) is True
    assert breaker.state("youtube") == CLOSED
    assert breaker.allow_request("youtube") is True
    assert breaker.consecutive_failures("youtube") == 0
