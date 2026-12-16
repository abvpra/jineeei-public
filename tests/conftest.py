import os
import uuid
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


FAST_DRAWS = 60  # luck-band draws under JINEEEI_TEST_FAST (config says 300); tests of the band itself pass `reps` / `random_draws` explicitly
os.environ.setdefault("JINEEEI_TEST_FAST", "1")  # JINEEEI_TEST_FAST=0 runs the tests with the production draw counts
os.environ.setdefault("JINEEEI_GROWW_USAGE", "0")
os.environ.setdefault("GROWW_LIVE", "0")  # config/groww.toml has live = true; tests of the live path pass their own config or set GROWW_LIVE  # Groww API usage counting writes to the database; tests that check it inject their own counter


def _cap_draws(node):
    """Lower the config's luck-band draw counts (`reps`, `random_draws`) in a loaded TOML tree; everything else is untouched."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("reps", "random_draws") and isinstance(v, int) and not isinstance(v, bool):
                node[k] = min(v, FAST_DRAWS)
            else:
                _cap_draws(v)
    elif isinstance(node, list):
        for v in node:
            _cap_draws(v)
    return node


@pytest.fixture(scope="session", autouse=True)
def _fast_draws():
    """Under JINEEEI_TEST_FAST every loaded config has at most FAST_DRAWS luck-band draws. Production defaults are unchanged."""
    if os.environ.get("JINEEEI_TEST_FAST", "1") in ("", "0"):
        yield
        return
    import tomllib

    real = tomllib.load
    tomllib.load = lambda *a, **k: _cap_draws(real(*a, **k))
    try:
        yield
    finally:
        tomllib.load = real


@pytest.fixture(autouse=True)
def _fresh_price_book():
    """The price book keeps a stock's row in memory for 15 s; one test's prices must not reach the next."""
    from jineeei.web import pricebook

    pricebook.MEMO.clear()
    yield
    pricebook.MEMO.clear()


@pytest.fixture(autouse=True)
def _private_folders(monkeypatch, tmp_path):
    """Reports and the live cache default to ~/reports and ~/cache; a test run (or a second worker) must not write there or share them."""
    from jineeei.web import jobs, live, server

    monkeypatch.setattr(jobs, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(jobs, "RESEARCH_REPORT", tmp_path / "reports" / "research-check.txt")
    monkeypatch.setattr(jobs, "RESEARCH_FINDINGS", tmp_path / "reports" / "research-check.json")
    monkeypatch.setattr(server, "RESEARCH_REPORT", tmp_path / "reports" / "research-check.txt")
    monkeypatch.setattr(server, "RESEARCH_FINDINGS", tmp_path / "reports" / "research-check.json")
    monkeypatch.setattr(live, "CACHE_DIR", tmp_path / "cache")


@pytest.fixture(autouse=True)
def _own_av_ledger(monkeypatch, tmp_path_factory):
    """Tests never read or write the real Alpha Vantage call ledger in the home folder."""
    from jineeei import av_budget

    monkeypatch.setattr(av_budget, "PATH", tmp_path_factory.mktemp("av") / "av_budget.json")


@pytest.fixture(autouse=True)
def _baseline_exits_config(monkeypatch, tmp_path_factory):
    """The exit tests describe the engine (v0 numbers, a market table, a policy switch), not today's live policy. They read a frozen
    copy of config/exits.toml from before the 24 Nov 2026 switch to p_hold; tests/test_live_config.py checks the live file itself."""
    import shutil

    from jineeei.research import exits

    d = tmp_path_factory.mktemp("exits_cfg")
    shutil.copy(Path(__file__).parent / "data" / "exits_baseline.toml", d / "exits.toml")
    monkeypatch.setattr(exits, "CONFIG_DIR", d)


@pytest.fixture(autouse=True)
def _keep_every_stage_in_the_list(monkeypatch):
    """The Recommended list leaves Late and Falling stocks out in production (config/recommended.toml [exclude]). Most tests plant random price
    series and look at the order and the sector caps, not at stages; tests/test_recommended_exclude.py switches the real rule on."""
    from jineeei.research import pool_eval

    monkeypatch.setattr(pool_eval, "exclude_config", lambda: {"enabled": False, "stages": ["late", "falling"]})


@pytest.fixture(autouse=True)
def _steps_in_process(monkeypatch):
    """Nightly steps run as separate processes in production; tests call them directly."""
    monkeypatch.setenv("JINEEEI_STEP_PROCESSES", "0")
    monkeypatch.setenv("JINEEEI_JOB_LOG", "0")  # the run log (job_runs) is off unless a test is about it


def pytest_collection_modifyitems(items):
    """Tag the tests listed in tests/slow_tests.txt (one node id per line, `#` comments) with the `slow` marker.
    Regenerate the list from `pytest --durations=40` when the slowest tests change."""
    f = Path(__file__).parent / "slow_tests.txt"
    slow = {x.strip() for x in f.read_text().splitlines() if x.strip() and not x.startswith("#")} if f.exists() else set()
    for item in items:
        if item.nodeid in slow:
            item.add_marker(pytest.mark.slow)


@pytest.fixture
def fixture_text():
    return lambda name: (FIX / name).read_text()


@pytest.fixture(scope="session")
def _template_db():
    """This worker's migrated template database (built once per code hash; tests clone it)."""
    admin_url = os.environ.get("JINEEEI_TEST_ADMIN_URL")
    if not admin_url:
        pytest.skip("JINEEEI_TEST_ADMIN_URL not set")
    import _snap

    return _snap.configure(admin_url)


@pytest.fixture
def conn(_template_db):
    """A fresh throwaway database per test, cloned from the migrated template (tests/_snap.py). Set JINEEEI_TEST_ADMIN_URL to enable.
    `JINEEEI_TEST_NO_TEMPLATE=1` migrates a new database from scratch instead (the old way)."""
    import _snap
    import psycopg

    if os.environ.get("JINEEEI_TEST_NO_TEMPLATE"):
        from jineeei.db import migrate

        name = f"jineeei_test_{uuid.uuid4().hex[:8]}"
        with psycopg.connect(os.environ["JINEEEI_TEST_ADMIN_URL"], autocommit=True) as admin:
            admin.execute(f"CREATE DATABASE {name}")
        url = os.environ["JINEEEI_TEST_ADMIN_URL"].rsplit("/", 1)[0] + f"/{name}"
        c = psycopg.connect(url)
        migrate(c)
        c._snap_chain = None  # no snapshots in this mode
    else:
        name, url = _snap.new_database()
        c = psycopg.connect(url)
        c._snap_chain = ()  # synthetic.populate() may load a snapshot into this connection
    c.test_url = url  # for code under test that opens its own connection
    yield c
    c.close()
    if _snap.ADMIN_URL:
        _snap.drop_database(name)
    else:
        with psycopg.connect(os.environ["JINEEEI_TEST_ADMIN_URL"], autocommit=True) as admin:
            admin.execute(f"DROP DATABASE {name}")


def pytest_sessionstart(session):
    from jineeei.web import jsbundle

    jsbundle.write_app_js()  # ~25 tests read static/app.js from disk; it is generated from static/js/
