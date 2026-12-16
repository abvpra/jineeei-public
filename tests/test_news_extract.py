"""News catalysts, part 1-2: the pre-filter, number validation on planted filings (lakh / crore, a number the text does not contain),
unit conversion, release timing (an item after the close never enters that day), materiality maths."""

import datetime as dt

import pytest

from jineeei.research import news_extract as nx
from jineeei.research import news_materiality as nm

CFG = nx.load_config()
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# ----------------------------------------------------------------------------- pre-filter
@pytest.mark.parametrize("head", ["XYZ bags order worth Rs 450 crore", "Letter of Award received from NHAI", "Monthly business update for October",
                                  "Approval received from USFDA", "Board approves buyback of shares", "Intimation of fund raise through QIP"])
def test_prefilter_keeps_catalyst_headlines(head):
    assert nx.prefilter(head, None, CFG)


@pytest.mark.parametrize("head", ["Trading window closure", "Newspaper publication of notice", "Loss of share certificate", "Analyst call intimation",
                                  "Compliance certificate under Regulation 74(5)", "Loan agreement signed"])
def test_prefilter_drops_routine_filings_and_does_not_match_loa_inside_loan(head):
    assert not nx.prefilter(head, None, CFG)


def test_prefilter_matches_whole_words_only():
    assert not nx.prefilter("Reorder level changed", None, CFG)  # "order" inside a longer word
    assert nx.prefilter("Intimation", "The company has received a new order", CFG)  # attachment text counts


# ----------------------------------------------------------------------------- numbers against the text
TEXT = "ABC Ltd has received an order worth Rs. 1,250.5 crore from the Ministry of Defence for a period of 3 years. Order book now stands at Rs 8,400 crore."


def raw(**kw):
    base = {"type": "order_win", "direction": 1, "amount": "1,250.5", "amount_unit": "crore", "counterparty": "govt",
            "counterparty_name": "Ministry of Defence", "period": "3 years", "yoy_pct": None, "order_book": "8,400", "order_book_unit": "crore"}  # fmt: skip
    return base | kw


def test_crore_amount_is_kept_and_converted():
    r = nx.clean(raw(), TEXT, "IN", CFG)
    assert r["type"] == "order_win" and r["amount"] == pytest.approx(1250.5) and r["amount_unit"] == "INR_cr"
    assert r["order_book"] == pytest.approx(8400)
    assert r["counterparty"] == "govt" and r["counterparty_name"] == "Ministry of Defence"
    assert r["period_months"] == 36 and r["dropped"] == []


def test_lakh_is_converted_to_crore():
    r = nx.clean(raw(amount="250", amount_unit="lakh"), "Order of Rs. 250 lakh received from a private customer for 6 months.", "IN", CFG)
    assert r["amount"] == pytest.approx(2.5)  # 100 lakh = 1 crore


def test_indian_digit_grouping_is_the_same_number():
    text = "Order value Rs. 12,50,000 crore is wrong but the grouping 1,25,000 is read the same as 125000"
    r = nx.clean(raw(amount="125000", amount_unit="crore", period=None, order_book=None, order_book_unit=None, counterparty_name=None), text, "IN", CFG)
    assert r["amount"] == pytest.approx(125000)


def test_a_number_not_in_the_text_is_dropped_and_listed():
    r = nx.clean(raw(amount="9,999", amount_unit="crore"), TEXT, "IN", CFG)
    assert r["amount"] is None and "amount" in r["dropped"]


def test_a_made_up_period_and_name_are_dropped():
    r = nx.clean(raw(period="15 years", counterparty_name="Ministry of Finance"), TEXT, "IN", CFG)
    assert r["period_months"] is None and "period" in r["dropped"]
    assert r["counterparty_name"] is None and "counterparty_name" in r["dropped"]


def test_unknown_unit_drops_the_amount():
    r = nx.clean(raw(amount="1,250.5", amount_unit="gazillion"), TEXT, "IN", CFG)
    assert r["amount"] is None and any(d.startswith("amount") for d in r["dropped"])


def test_us_million_and_no_rupee_conversion():
    r = nx.clean({"type": "order_win", "amount": "45", "amount_unit": "million", "counterparty": "govt"}, "Awarded a $45 million contract by the Navy.", "US", CFG)
    assert r["amount"] == pytest.approx(45)
    r = nx.clean({"type": "order_win", "amount": "45", "amount_unit": "crore"}, "Order of 45 crore", "US", CFG)
    assert r["amount"] is None  # no exchange rate is guessed


def test_not_a_catalyst_type_returns_none():
    assert nx.clean({"type": "other"}, "Board meeting notice", "IN", CFG) is None
    assert nx.clean({"type": "gibberish"}, "x", "IN", CFG) is None


def test_sales_update_growth_must_be_in_the_text():
    t = "Total sales volume for October grew 18% year on year to 4.2 lakh units."
    ok = nx.clean({"type": "sales_update", "yoy_pct": "18"}, t, "IN", CFG)
    assert ok["yoy_pct"] == 18
    bad = nx.clean({"type": "sales_update", "yoy_pct": "41"}, t, "IN", CFG)
    assert bad["yoy_pct"] is None and "yoy_pct" in bad["dropped"]


# ----------------------------------------------------------------------------- release timing
SESS = [dt.date(2026, 11, d) for d in (2, 3, 4, 5, 6, 9, 10)]  # Mon..Fri, then the next week (Nov 7-8 weekend)


def ts(day, hh, mm=0):
    return dt.datetime(2026, 11, day, hh, mm, tzinfo=IST)


def test_pre_open_item_is_day_1_that_same_session():
    r = nx.release_timing("IN", ts(3, 8, 20), SESS)
    assert r["timing"] == "pre_open" and r["first_session"] == dt.date(2026, 11, 3) and r["ref_session"] == dt.date(2026, 11, 2)


def test_market_hours_item_has_day_1_next_session():
    r = nx.release_timing("IN", ts(3, 11, 0), SESS)
    assert r["timing"] == "market_hours" and r["first_session"] == dt.date(2026, 11, 4) and r["ref_session"] == dt.date(2026, 11, 2)


def test_after_close_item_never_enters_that_day():
    r = nx.release_timing("IN", ts(3, 16, 5), SESS)
    assert r["timing"] == "after_close"
    assert r["ref_session"] == dt.date(2026, 11, 3)  # the close it can already see is that day's: the gap base
    assert r["first_session"] == dt.date(2026, 11, 4)  # day 1 is the next session, not the one it was published on


def test_exactly_at_the_close_is_after_close():
    assert nx.release_timing("IN", ts(3, 15, 30), SESS)["timing"] == "after_close"
    assert nx.release_timing("IN", ts(3, 15, 29), SESS)["timing"] == "market_hours"


def test_holiday_and_weekend_items_run_to_the_next_session():
    r = nx.release_timing("IN", ts(7, 10, 0), SESS)  # a Saturday
    assert r["timing"] == "holiday" and r["ref_session"] == dt.date(2026, 11, 6) and r["first_session"] == dt.date(2026, 11, 9)
    r = nx.release_timing("IN", ts(8, 23, 30), SESS)
    assert r["timing"] == "holiday" and r["first_session"] == dt.date(2026, 11, 9)


def test_naive_time_is_refused():
    with pytest.raises(ValueError):
        nx.release_timing("IN", dt.datetime(2026, 11, 3, 9, 0), SESS)


def test_us_session_times_follow_new_york_with_the_early_close():
    o, c = nx.session_times("US", dt.date(2026, 11, 27))  # day after Thanksgiving: closes 13:00
    assert (c - o) < dt.timedelta(hours=4)
    o, c = nx.session_times("US", dt.date(2026, 11, 3))
    assert (c - o) == dt.timedelta(hours=6, minutes=30)


# ----------------------------------------------------------------------------- materiality
@pytest.mark.parametrize("pct, bucket", [(0.01, "small"), (0.05, "meaningful"), (0.2, "large"), (0.5, "transformational")])
def test_revenue_share_buckets(pct, bucket):
    r = nm.compute({"type": "order_win", "amount": 1000 * pct}, {"rev_ttm": 1000.0, "mcap": None}, CFG)
    assert r["bucket"] == bucket and r["mat_rev_pct"] == pytest.approx(pct)


def test_the_higher_of_revenue_and_market_cap_counts():
    r = nm.compute({"type": "order_win", "amount": 100.0}, {"rev_ttm": 10_000.0, "mcap": 500.0}, CFG)  # 1% of revenue (small), 20% of market cap (transformational)
    assert r["bucket"] == "transformational" and r["mat_mcap_pct"] == pytest.approx(0.2)


def test_no_base_is_unsized_not_small():
    assert nm.compute({"type": "order_win", "amount": 100.0}, {}, CFG)["bucket"] == "unsized"
    assert nm.compute({"type": "order_win", "amount": None}, {"rev_ttm": 100.0}, CFG)["bucket"] == "unsized"


def test_order_book_change():
    r = nm.compute({"type": "order_win", "amount": 100.0, "order_book": 600.0}, {"rev_ttm": 1000.0}, CFG)
    assert r["mat_book_pct"] == pytest.approx(100 / 500)


def test_sales_update_growth_against_the_last_four_updates():
    ctx = {"prior_yoys": [4.0, 6.0, 5.0, 5.0]}
    r = nm.compute({"type": "sales_update", "yoy_pct": 30.0}, ctx, CFG)
    assert r["mat_growth_pp"] == pytest.approx(25.0) and r["bucket"] == "large"
    # fewer than min_prior_updates earlier updates: nothing to compare with
    assert nm.compute({"type": "sales_update", "yoy_pct": 30.0}, {"prior_yoys": [5.0]}, CFG)["bucket"] == "unsized"
    # only the last 4 count
    r = nm.compute({"type": "sales_update", "yoy_pct": 30.0}, {"prior_yoys": [90.0, 5.0, 5.0, 5.0, 5.0]}, CFG)
    assert r["mat_growth_pp"] == pytest.approx(25.0)
