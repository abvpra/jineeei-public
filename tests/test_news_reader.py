"""News reader (ML plan Step 3): reply parsing, resumable labelling with a fake reader, bake-off agreement, spot-check
accuracy, features by session, and the decay test finding a planted effect only where it was planted."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jineeei.research import data
from jineeei.research import news_reader as nr
from jineeei.web.server import create_app

H = {"X-Jineeei-Action": "1"}


# ------------------------------------------------------------------ parsing and readers
def test_parse_label_accepts_json_inside_text_and_clamps():
    lab = nr.parse_label('Sure: {"type": "Order Win", "sentiment": 3.4, "confidence": 1.7} done')
    assert lab == {"type": "order_win", "sentiment": 2, "confidence": 1.0}
    assert nr.parse_label('{"type": "routine", "sentiment": 0}')["confidence"] == 0.5


@pytest.mark.parametrize("bad", ["", "no json", '{"type": "weather", "sentiment": 1}', '{"type": "results"}',
                                 '{"type": "results", "sentiment": "up"}'])  # fmt: skip
def test_parse_label_rejects_unusable_replies(bad):
    with pytest.raises(nr.ReaderError):
        nr.parse_label(bad)


class Resp:
    def __init__(self, body, status=200):
        self._b, self.status_code = body, status

    def json(self):
        return self._b

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(str(self.status_code))


def test_ollama_reader_reads_the_chat_reply_and_reports_missing_model(monkeypatch):
    sent = {}

    def post(url, json=None, timeout=None):
        sent.update(url=url, body=json)
        return Resp({"message": {"content": '{"type": "results", "sentiment": 1, "confidence": 0.9}'}})

    monkeypatch.setattr(nr.requests, "post", post)
    monkeypatch.setattr(nr.requests, "get", lambda url, timeout=None: Resp({"models": [{"name": "qwen3:4b"}]}))
    r = nr.OllamaReader("qwen3:4b", "http://x:1")
    assert r.available() == (True, "")
    assert r.label("Profit up 20%")["sentiment"] == 1
    assert sent["url"] == "http://x:1/api/chat" and sent["body"]["format"] == "json" and sent["body"]["stream"] is False
    ok, why = nr.OllamaReader("qwen3:8b", "http://x:1").available()
    assert not ok and "ollama pull qwen3:8b" in why


def test_ollama_off_is_reported_not_raised(monkeypatch):
    def boom(url, timeout=None):
        raise nr.requests.ConnectionError("refused")

    monkeypatch.setattr(nr.requests, "get", boom)
    ok, why = nr.OllamaReader("qwen3:4b").available()
    assert not ok and "not answering" in why


def test_item_text_joins_headline_and_summary_once():
    assert nr.item_text("A", "B") == "A\nB" and nr.item_text("A", "A") == "A" and len(nr.item_text("x" * 900, None)) == 700


# ------------------------------------------------------------------ labelling in the database
class Fake:
    """A reader whose label depends on the headline; fails for headlines containing 'FAIL'."""

    name = "fake"

    def __init__(self, model="fake-a", flip=False):
        self.model, self.flip = model, flip
        self.calls = 0

    def available(self):
        return True, ""

    def label(self, text):
        self.calls += 1
        if "FAIL" in text:
            raise nr.ReaderError("bad reply")
        s = 2 if "record" in text else (-2 if "fraud" in text else 0)
        return {"type": "results" if s else "routine", "sentiment": -s if self.flip else s, "confidence": 0.9}


def add_news(conn, n=12, market="IN", start=dt.datetime(2026, 9, 1, 5, 0, tzinfo=dt.UTC)):
    for i in range(n):
        head = ["record profit", "fraud probe", "trading window closure"][i % 3]
        conn.execute(
            "INSERT INTO news_items (id, market, symbol, published_at, headline, summary, url, source, kind) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,'t','news')",
            (f"n{i}", market, f"S{i % 4}", start + dt.timedelta(hours=i), f"{head} {i}", None, f"http://x/{i}"),
        )
    conn.commit()


def test_classify_is_resumable_and_stops_after_a_run_of_failures(conn):
    add_news(conn, 9)
    r = Fake()
    items = nr.pending(conn, "fake-a", limit=4)
    assert [i["id"] for i in items] == ["n8", "n7", "n6", "n5"]  # newest first
    res = nr.classify(conn, r, items, batch=2)
    assert res["labelled"] == 4 and res["failed"] == 0
    rest = nr.pending(conn, "fake-a", limit=100)
    assert len(rest) == 5 and "n8" not in {i["id"] for i in rest}  # resumes where it stopped
    nr.classify(conn, r, rest)
    assert nr.pending(conn, "fake-a") == []
    assert conn.execute("SELECT count(*) FROM news_labels WHERE model='fake-a'").fetchone()[0] == 9
    row = conn.execute("SELECT type, sentiment FROM news_labels WHERE news_id='n0' AND model='fake-a'").fetchone()
    assert row == ("results", 2)


def test_classify_gives_up_when_the_reader_keeps_failing(conn):
    add_news(conn, 6)
    conn.execute("UPDATE news_items SET headline = 'FAIL ' || headline")
    conn.commit()
    res = nr.classify(conn, Fake(), nr.pending(conn, "fake-a"), max_failures=3)
    assert res["labelled"] == 0 and res["failed"] == 3 and res["stopped_early"]


def test_sample_is_repeatable_and_the_same_for_every_model(conn):
    add_news(conn, 12)
    a = [i["id"] for i in nr.sample_items(conn, "m1", 5, seed=1)]
    b = [i["id"] for i in nr.sample_items(conn, "m2", 5, seed=1)]
    c = [i["id"] for i in nr.sample_items(conn, "m1", 5, seed=2)]
    assert a == b and len(set(a)) == 5 and a != c


def test_bakeoff_agreement_speed_and_skipped_model(conn, monkeypatch):
    add_news(conn, 12)
    readers = {"m1": Fake("m1"), "m2": Fake("m2", flip=True)}

    class Off:
        model = "m3"

        def available(self):
            return False, "model m3 isn't pulled"

    monkeypatch.setattr(nr, "make_reader", lambda m, cfg=None: readers.get(m) or Off())
    r = nr.bakeoff(conn, ["m1", "m2", "m3"], 9, seed=3, cfg=nr.load_config())
    assert [m.get("labelled") for m in r["models"][:2]] == [9, 9] and "skipped" in r["models"][2]
    a = r["agreement"][0]
    assert a["n"] == 9 and a["same_type"] == 1.0
    assert a["same_direction"] == pytest.approx(3 / 9, abs=0.01)  # only the 3 neutral items agree once flipped
    assert conn.execute("SELECT count(*) FROM news_labels WHERE sample").fetchone()[0] == 18
    assert "skipped" in nr.text_bakeoff(r)


def test_spot_check_serves_unchecked_and_accuracy_per_model(conn):
    add_news(conn, 6)
    for m in ("m1", "m2"):
        nr.classify(conn, Fake(m), nr.pending(conn, m, limit=6), sample=True)
    first = nr.next_to_check(conn, "m1")[0]
    assert first["model"] == "m1" and first["headline"]
    nr.save_check(conn, first["news_id"], "m1", "right")
    nr.save_check(conn, nr.next_to_check(conn, "m1")[0]["news_id"], "m1", "wrong", "mna")
    with pytest.raises(LookupError):
        nr.save_check(conn, "nope", "m1", "right")
    with pytest.raises(ValueError):
        nr.save_check(conn, first["news_id"], "m1", "wrong", "weather")
    s = {m["model"]: m for m in nr.summary(conn)["models"]}
    assert s["m1"]["checked"] == 2 and s["m1"]["right"] == 1 and s["m1"]["accuracy"] == 0.5 and not s["m1"]["enough"]
    assert s["m2"]["checked"] == 0 and s["m2"]["accuracy"] is None
    assert len(nr.next_to_check(conn, "m1", 10)) == 4  # checked ones don't come back
    # a mind change replaces the verdict
    nr.save_check(conn, first["news_id"], "m1", "wrong", "results")
    assert conn.execute("SELECT verdict, correct_type FROM news_label_checks WHERE news_id=%s", (first["news_id"],)).fetchone() == ("wrong", "results")


def test_spot_check_measures_type_sentiment_and_direction_separately(conn):
    add_news(conn, 4)
    nr.classify(conn, Fake("m1"), nr.pending(conn, "m1", limit=4), sample=True)
    rows = nr.next_to_check(conn, "m1", 4)
    assert len(rows) == 4
    lab = {r["news_id"]: r for r in rows}
    ids = list(lab)

    def flip(i):  # a sentiment on the other side of zero, or +1 for a neutral label
        return -1 if lab[i]["sentiment"] > 0 else 1

    nr.save_check(conn, ids[0], "m1", "right")
    nr.save_check(conn, ids[1], "m1", "wrong", None, flip(ids[1]))  # type fine, sentiment wrong (opposite direction)
    nr.save_check(conn, ids[2], "m1", "wrong", "mna" if lab[ids[2]]["type"] != "mna" else "results", None)  # type wrong, sentiment fine
    nr.save_check(conn, ids[3], "m1", "wrong")  # says nothing about which part
    m = nr.summary(conn)["models"][0]
    assert m["checked"] == 4 and m["right"] == 1 and m["accuracy"] == 0.25
    assert m["parts_checked"] == 3  # the last one is counted in neither part
    assert m["type_accuracy"] == pytest.approx(2 / 3, abs=0.001)  # right, fine, wrong
    assert m["sentiment_accuracy"] == pytest.approx(2 / 3, abs=0.001)  # right, wrong, fine
    assert m["direction_accuracy"] == pytest.approx(2 / 3, abs=0.001)
    with pytest.raises(ValueError):
        nr.save_check(conn, ids[0], "m1", "wrong", None, 3)


def test_api_shows_the_next_label_and_saves_a_check(conn, monkeypatch):
    add_news(conn, 3)
    nr.classify(conn, Fake("m1"), nr.pending(conn, "m1"), sample=True)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    c = TestClient(create_app())
    d = c.get("/api/research/news-reader").json()
    assert d["models"][0]["labels"] == 3 and d["next"]["model"] == "m1" and "results" in d["all_types"]
    body = {"news_id": d["next"]["news_id"], "model": "m1", "verdict": "wrong", "correct_type": "mna"}
    assert c.post("/api/research/news-reader/check", json=body).status_code in (400, 403)  # needs the action header
    assert c.post("/api/research/news-reader/check", json=body, headers=H).json() == {"ok": True}
    assert c.post("/api/research/news-reader/check", json=body | {"news_id": "zzz"}, headers=H).status_code == 404
    assert c.post("/api/research/news-reader/check", json=body | {"correct_type": "weather"}, headers=H).status_code == 422
    assert c.post("/api/research/news-reader/check", json=body | {"correct_type": None, "correct_sentiment": 9}, headers=H).status_code == 422
    assert c.post("/api/research/news-reader/check", json=body | {"correct_type": None, "correct_sentiment": -1}, headers=H).json() == {"ok": True}
    assert c.get("/api/research/news-reader?model=m1").json()["models"][0]["checked"] == 1


# ------------------------------------------------------------------ sessions and features
def utc(day: str, hh: int, mm: int, tz="Asia/Kolkata") -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hh:02d}:{mm:02d}").tz_localize(tz).tz_convert("UTC")


def test_after_the_close_an_item_counts_from_the_next_session():
    idx = pd.bdate_range("2026-10-05", periods=8)  # Mon 5 Oct ... Wed 14 Oct
    pub = pd.Series([utc("2026-10-07", 10, 0), utc("2026-10-07", 15, 45), utc("2026-10-09", 18, 0), utc("2026-10-10", 11, 0)])
    pos = nr.effective_sessions(pub, idx, "IN")
    assert [idx[p].strftime("%a %d") for p in pos] == ["Wed 07", "Thu 08", "Mon 12", "Mon 12"]
    us = nr.effective_sessions(pd.Series([utc("2026-10-07", 15, 30, "America/New_York"), utc("2026-10-07", 16, 5, "America/New_York")]), idx, "US")
    assert list(us) == [2, 3]


def panel(T=60, N=6, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-06-01", periods=T)
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (T, N)), axis=0), index=idx, columns=[f"S{j}" for j in range(N)])
    return idx, close


def test_features_window_counts_types_and_market_mean():
    idx, close = panel()
    day = idx[20].strftime("%Y-%m-%d")
    lab = pd.DataFrame({
        "symbol": ["S0", "S0", "S1"],
        "published_at": [utc(day, 10, 0), utc(idx[22].strftime("%Y-%m-%d"), 10, 0), utc(day, 11, 0)],
        "type": ["results", "legal_regulatory", "order_win"], "sentiment": [2, -1, 1], "confidence": [0.9, 0.8, 0.3]})  # fmt: skip
    f = nr.compute_features(lab, idx, close, "IN")
    s0 = f[f.symbol == "S0"].set_index("as_of")
    assert "S1" not in set(f.symbol)  # confidence under 0.5 is ignored
    assert s0.loc[idx[20], "llm_n5"] == 1 and s0.loc[idx[20], "llm_sent_mean5"] == 2 and s0.loc[idx[20], "llm_results5"] == 1
    assert s0.loc[idx[22], "llm_n5"] == 2 and s0.loc[idx[22], "llm_sent_mean5"] == pytest.approx(0.5)
    assert s0.loc[idx[22], "llm_sent_min5"] == -1 and s0.loc[idx[22], "llm_legal5"] == 1 and s0.loc[idx[22], "llm_neg5"] == 1
    assert s0.loc[idx[22], "llm_sent_day"] == -1
    assert idx[19] not in s0.index  # nothing is known before the item
    assert idx[26] in s0.index and idx[27] not in s0.index  # the window is 5 sessions: day 22 item leaves after day 26
    assert s0.loc[idx[20], "llm_mkt_sent"] == 2 and not np.isnan(s0.loc[idx[20], "llm_react"])


def test_features_never_use_the_future_return_or_later_news():
    idx, close = panel()
    lab = pd.DataFrame({"symbol": ["S0"], "published_at": [utc(idx[30].strftime("%Y-%m-%d"), 10, 0)], "type": ["results"],
                        "sentiment": [2], "confidence": [0.9]})  # fmt: skip
    a = nr.compute_features(lab, idx, close, "IN")
    c2 = close.copy()
    c2.iloc[40:] *= 3  # a later price change must not alter earlier rows
    b = nr.compute_features(lab, idx, c2, "IN")
    keep = a["as_of"] <= idx[35]
    pd.testing.assert_frame_equal(a[keep].reset_index(drop=True), b[b["as_of"] <= idx[35]].reset_index(drop=True))


# ------------------------------------------------------------------ decay test
def planted(effect_day0=0.03, n_events=120, seed=4):
    rng = np.random.default_rng(seed)
    T, N = 160, 40
    idx = pd.bdate_range("2026-01-05", periods=T)
    ret = rng.normal(0, 0.01, (T, N))
    rows = []
    for _ in range(n_events):
        j, t = int(rng.integers(N)), int(rng.integers(5, T - 25))
        sign = 1 if rng.random() < 0.5 else -1
        ret[t, j] += sign * effect_day0  # only the reaction day moves
        rows.append((f"S{j}", utc(idx[t].strftime("%Y-%m-%d"), 10, 0), "results", 2 * sign, 0.9))
    close = pd.DataFrame(100 * np.cumprod(1 + ret, axis=0), index=idx, columns=[f"S{j}" for j in range(N)])
    return pd.DataFrame(rows, columns=["symbol", "published_at", "type", "sentiment", "confidence"]), close


def test_decay_finds_the_planted_day0_effect_and_nothing_after():
    lab, close = planted()
    ev = nr.decay_events(lab, close, "IN", 1)
    res = {b["bucket"]: b for b in nr.decay(ev, 30, 200)}
    assert res["day 0 (the reaction)"]["verdict"] == "real effect" and res["day 0 (the reaction)"]["mean_pct"] > 2
    assert all(res[k]["verdict"] == "nothing" for k in ("+1", "+2", "+3 to +5", "+6 to +10"))


def test_decay_says_so_when_there_are_too_few_events():
    lab, close = planted(n_events=10)
    out = nr.decay(nr.decay_events(lab, close, "IN", 1), 30, 50)
    assert all("under 30" in b["verdict"] for b in out[:3]) and "no data" in nr.decay(pd.DataFrame())[0]["verdict"]


def test_decay_run_uses_only_news_after_the_cutoff(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=2, start=dt.date(2025, 1, 6))
    sym = conn.execute("SELECT symbol FROM instruments WHERE market='IN' LIMIT 1").fetchone()[0]
    for i, day in enumerate(["2025-03-10", "2025-09-10"]):
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, source, kind) "
                     "VALUES (%s,'IN',%s,%s,'record profit','t','news')", (f"d{i}", sym, f"{day}T05:00:00Z"))  # fmt: skip
        conn.execute("INSERT INTO news_labels (news_id, model, prompt_version, type, sentiment, confidence) "
                     "VALUES (%s,'m1',1,'results',2,0.9)", (f"d{i}",))  # fmt: skip
    conn.commit()
    cfg = nr.load_config()
    with data.research_connection(conn.test_url) as rc:
        early = nr.run_decay(rc, "IN", "m1", after=dt.date(2025, 1, 1), end=dt.date(2025, 12, 1), cfg=cfg)
        late = nr.run_decay(rc, "IN", "m1", after=dt.date(2025, 6, 1), end=dt.date(2025, 12, 1), cfg=cfg)
        assert "no knowledge cutoff" in nr.run_decay(rc, "IN", "unknown-model", cfg=cfg)["error"]
    assert early["events"] == 2 and late["events"] == 1
    assert "news after 2025-06-01" in nr.text_decay(late)


def test_build_features_writes_and_replaces_rows(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=2, start=dt.date(2025, 1, 6))
    sym = conn.execute("SELECT symbol FROM instruments WHERE market='IN' LIMIT 1").fetchone()[0]
    conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, source, kind) "
                 "VALUES ('f1','IN',%s,'2025-05-12T05:00:00Z','record profit','t','news')", (sym,))  # fmt: skip
    conn.execute("INSERT INTO news_labels (news_id, model, prompt_version, type, sentiment, confidence) "
                 "VALUES ('f1','m1',1,'results',2,0.9)")  # fmt: skip
    conn.commit()
    cfg = nr.load_config()
    with data.research_connection(conn.test_url) as rc:
        r = nr.build_features(rc, conn, "IN", "m1", start=dt.date(2025, 5, 1), end=dt.date(2025, 5, 30), cfg=cfg)
        nr.build_features(rc, conn, "IN", "m1", start=dt.date(2025, 5, 1), end=dt.date(2025, 5, 30), cfg=cfg)
    assert r["ok"] and r["rows"] == 5  # 12 May + the next four sessions
    rows = conn.execute("SELECT as_of, llm_n5, llm_sent_mean5, llm_results5 FROM news_features_daily ORDER BY as_of").fetchall()
    assert rows[0][0] == dt.date(2025, 5, 12) and rows[0][1:] == (1.0, 2.0, 1.0)
    assert conn.execute("SELECT count(*) FROM news_features_daily").fetchone()[0] == 5  # rebuilt, not duplicated
    json.dumps(r)


def test_the_nightly_set_is_liquid_non_routine_and_recent(conn):
    """Review fixes C item 7: liquid-universe stocks only, no routine filings, last 30 days; --backfill (priority off) takes the rest."""
    from synthetic import populate

    populate(conn, n_in=45, n_us=0, start=dt.date(2025, 1, 6))
    liquid = conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1").fetchone()[0]
    today = dt.date(2026, 11, 24)
    rows = [("a", liquid, today - dt.timedelta(days=2), "record profit"),
            ("b", liquid, today - dt.timedelta(days=40), "record profit old"),          # older than 30 days
            ("c", liquid, today - dt.timedelta(days=1), "Trading Window closure"),      # routine
            ("d", "NOTLIQUID", today - dt.timedelta(days=1), "record profit elsewhere"),  # outside the liquid universe
            ("e", liquid, today - dt.timedelta(days=5), "order win")]
    for i, sym, d, h in rows:
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, url, source, kind) VALUES (%s,'IN',%s,%s,%s,NULL,'http://x','t','news')",
                     (i, sym, dt.datetime.combine(d, dt.time(5, 0), tzinfo=dt.UTC), h))
    conn.commit()
    got = [x["id"] for x in nr.pending(conn, "m", priority=True, today=today)]
    assert got == ["a", "e"]  # newest first
    assert [x["id"] for x in nr.pending(conn, "m", priority=True, today=today, days=60)] == ["a", "e", "b"]
    assert {x["id"] for x in nr.pending(conn, "m", limit=100)} == {"a", "b", "c", "d", "e"}  # the backfill takes everything
    cfg = nr.load_config()
    assert cfg["model"] == "qwen3.5:4b" and "llama3.2:3b" not in cfg["models"] and cfg["priority"]["days"] == 30
