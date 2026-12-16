"""Earnings-quality inputs: SEC cash-flow quarters from cumulative facts, the NSE parser's other income / exceptional /
bank lines (a synthetic J&K Bank-style filing), and the banks-only Marks part."""

import datetime as dt

import numpy as np
import pandas as pd

from jineeei.collectors import nse_fundamentals as nf
from jineeei.collectors import sec_cashflow as sc
from jineeei.research import marks


def kw(**k):
    return k


def E(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def test_derive_quarters_from_cumulative_year_to_date_facts():
    entries = [
        E("2025-01-01", "2025-03-31", 100, "2025-05-01"),
        E("2025-01-01", "2025-06-30", 250, "2025-08-01"),
        E("2025-01-01", "2025-09-30", 420, "2025-11-01"),
        E("2025-01-01", "2025-12-31", 640, "2026-02-10", "10-K"),
    ]
    q = {x["period_end"]: x for x in sc.derive_quarters(entries)}
    assert [q[dt.date(2025, m, d)]["val"] for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))] == [100, 150, 170, 220]
    assert q[dt.date(2025, 9, 30)]["filed"] == dt.date(2025, 11, 1)  # later of the two filings it came from
    assert q[dt.date(2025, 12, 31)]["period_start"] == dt.date(2025, 10, 1)


def test_first_filed_value_wins_over_a_restatement():
    entries = [E("2025-01-01", "2025-03-31", 100, "2025-05-01"), E("2025-01-01", "2025-03-31", 90, "2026-05-01"),
               E("2025-01-01", "2025-06-30", 250, "2025-08-01")]  # fmt: skip
    q = {x["period_end"]: x for x in sc.derive_quarters(entries)}
    assert q[dt.date(2025, 3, 31)]["val"] == 100 and q[dt.date(2025, 6, 30)]["val"] == 150


def test_missing_link_in_the_chain_skips_that_quarter_and_other_forms_are_ignored():
    entries = [E("2025-01-01", "2025-09-30", 420, "2025-11-01"), E("2025-01-01", "2025-03-31", 5, "2025-05-01", "8-K")]
    assert sc.derive_quarters(entries) == []


def test_quarters_from_facts_ocf_capex_fcf_and_availability():
    def tag(rows):
        return {"units": {"USD": rows}}

    facts = {"facts": {"us-gaap": {
        "NetCashProvidedByUsedInOperatingActivities": tag([E("2025-01-01", "2025-03-31", 100, "2025-05-01"),
                                                           E("2025-01-01", "2025-06-30", 250, "2025-08-01")]),
        "PaymentsToAcquirePropertyPlantAndEquipment": tag([E("2025-01-01", "2025-03-31", 40, "2025-05-02"),
                                                           E("2025-01-01", "2025-06-30", 110, "2025-08-01")])}}}  # fmt: skip
    rows = {r["period_end"]: r for r in sc.quarters_from_facts(facts)}
    q1, q2 = rows[dt.date(2025, 3, 31)], rows[dt.date(2025, 6, 30)]
    assert (q1["ocf"], q1["capex"], q1["fcf"]) == (100, 40, 60)
    assert (q2["ocf"], q2["capex"], q2["fcf"]) == (150, 70, 80)
    assert q1["available_on"] == dt.date(2025, 5, 2)  # the later of the two filings


def test_parse_quality_company_bank_and_nothing():
    co = nf.parse_quality({"OtherIncome": 70.0, "ExceptionalItemsBeforeTax": 12.0, "Revenue": 1.0})
    assert co == {"other_income": 70.0, "exceptional": 12.0}
    bank = nf.parse_quality({"InterestEarned": 2100.0, "InterestExpended": 1250.0, "Income": 3000.0,
                             "Advances": 125000.0, "PercentageOfGrossNonPerformingAssets": 4.1})  # fmt: skip
    assert bank["other_income"] == 900.0  # total income less interest earned
    assert bank["interest_earned"] == 2100.0 and bank["interest_expended"] == 1250.0 and bank["advances"] == 125000.0
    assert bank["gnpa_pct"] == 4.1
    assert nf.parse_quality({}) == {}
    assert nf.quality_values({"other_income": 1.0})[0] == 1.0 and len(nf.quality_values({})) == len(nf.QUALITY_COLS)


def test_bank_frame_and_score_rank_the_better_bank_higher():
    syms = pd.Index(["GOOD", "BAD", "PLAIN"])
    end = pd.Timestamp("2026-09-30")

    def rows(sym, ie1, ix1, adv1, g1, oi1, ie0, ix0, adv0, g0, oi0):
        return [kw(symbol=sym, period_end=end, consolidated=True, revenue=None, net_profit=None, eps=None,
                     available_on=end, other_income=oi1, interest_earned=ie1, interest_expended=ix1, advances=adv1, gnpa_pct=g1),
                kw(symbol=sym, period_end=end - pd.DateOffset(years=1), consolidated=True, revenue=None, net_profit=None,
                     eps=None, available_on=end, other_income=oi0, interest_earned=ie0, interest_expended=ix0, advances=adv0, gnpa_pct=g0)]  # fmt: skip

    res = pd.DataFrame(rows("GOOD", 2300, 1150, 115000, 1.8, 200, 2000, 1000, 100000, 2.0, 200)
                       + rows("BAD", 2100, 1250, 125000, 4.0, 900, 2000, 1200, 100000, 3.0, 300)
                       + [kw(symbol="PLAIN", period_end=end, consolidated=True, revenue=1.0, net_profit=1.0, eps=1.0,
                               available_on=end, other_income=None, interest_earned=None, interest_expended=None,
                               advances=None, gnpa_pct=None)])  # fmt: skip
    b = marks._bank_frame(res, syms, dt.date(2026, 10, 23))
    assert b.loc["PLAIN"].isna().all()  # not a bank: nothing is said
    s = marks._bank_score(b)
    assert s["GOOD"] > s["BAD"] and np.isnan(s["PLAIN"])


def test_bank_part_is_optional_with_zero_weight():
    assert marks.COMPONENTS["bank"]["optional"] and "bank" not in marks.EXTRAS


def test_real_bank_filing_gives_interest_earned_and_other_income_others_stay_empty():
    from pathlib import Path

    d = Path(__file__).parent / "fixtures" / "nse_integrated"
    bank = nf.parse_results_xbrl((d / "HDFCBANK_Q1FY27_consolidated.xml").read_bytes(), dt.date(2026, 6, 30))
    assert bank["interest_earned"] == 905753300000 and bank["other_income"] == 425350300000
    co = nf.parse_results_xbrl((d / "INFY_Q1FY27_consolidated.xml").read_bytes(), dt.date(2026, 6, 30))
    assert co.get("interest_earned") is None
