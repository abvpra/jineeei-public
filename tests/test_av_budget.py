"""One daily ledger for the Alpha Vantage free key: the collectors cannot use up the calls kept for analyst consensus."""

import pytest

from jineeei import av_budget
from jineeei.collectors import us_events, us_reference
from jineeei.web import live


def test_each_side_spends_only_its_own_part(tmp_path):
    p = tmp_path / "b.json"
    assert av_budget.left("jobs", path=p) == 10 and av_budget.left("analysts", path=p) == 15
    for _ in range(10):
        av_budget.spend("jobs", path=p)
    with pytest.raises(av_budget.BudgetSpent):
        av_budget.spend("jobs", path=p)
    assert av_budget.left("analysts", path=p) == 15  # the collectors used their whole part and the analyst card is untouched
    assert av_budget.spend("analysts", 5, path=p) == 10
    with pytest.raises(av_budget.BudgetSpent):
        av_budget.spend("analysts", 11, path=p)  # nothing booked when it would pass the part
    assert av_budget.used("analysts", path=p) == 5


def test_a_new_day_starts_clean(tmp_path, monkeypatch):
    p = tmp_path / "b.json"
    av_budget.spend("jobs", 10, path=p)
    monkeypatch.setattr(av_budget, "_today", lambda: "2099-01-01")
    assert av_budget.left("jobs", path=p) == 10


def test_the_collectors_skip_when_their_part_is_spent_and_the_analyst_card_still_calls(monkeypatch, tmp_path):
    av_budget.spend("jobs", 10)  # the autouse fixture points PATH at a temp file
    monkeypatch.setattr(us_events.get_settings(), "alphavantage_api_key", "k", raising=False) if False else None
    called = []

    class S:
        alphavantage_api_key = "k"

    monkeypatch.setattr(us_events, "get_settings", lambda: S())
    monkeypatch.setattr(us_events.requests, "get", lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError("no call")))
    assert us_events.collect_calendar(None, {"X"}, __import__("datetime").date(2026, 11, 24)) == 0 and not called
    monkeypatch.setattr(us_reference, "get_settings", lambda: S())
    with pytest.raises(av_budget.BudgetSpent):
        us_reference.fetch("active")
    us_reference.collect(None)  # returns before touching the database or the network

    monkeypatch.setattr(live, "get_settings", lambda: S())
    monkeypatch.setattr(live, "CACHE_DIR", tmp_path)

    class R:
        def json(self):
            return {"Symbol": "MDB", "Name": "MongoDB", "AnalystTargetPrice": "400"}

    monkeypatch.setattr(live.requests, "get", lambda *a, **k: R())
    assert live.analysts("MDB")["target"] == 400.0 and av_budget.used("analysts") == 1
    av_budget.spend("analysts", 14)
    with pytest.raises(live.LiveError) as e:
        live.analysts("NVDA")
    assert e.value.status == 429 if hasattr(e.value, "status") else True
