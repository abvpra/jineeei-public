"""The pages' data helpers for the 2-week return objective, and that the page script wires them in."""
from __future__ import annotations

import pathlib
import subprocess

from jineeei.web import services

APP_JS = pathlib.Path(services.__file__).parent / "static" / "app.js"


def test_expected_return_info_none_without_a_model():
    assert services.expected_return_info(None, "IN") is None
    assert services.expected_return_info({"returns": None, "params": {}}, "IN") is None


def test_expected_return_info_relative_target_and_trust():
    run = {"returns": {"target": "ret10_x", "status": "passed", "why": "beats both", "rank_by": "median"}, "params": {}}
    info = services.expected_return_info(run, "IN")
    assert info["relative"] is True and info["trusted"] is True and info["benchmark"] == "NIFTY 500"
    us = services.expected_return_info({"returns": {"target": "ret10", "status": "failed"}, "params": {}}, "US")
    assert us["relative"] is False and us["trusted"] is False and us["benchmark"] == "SPY"


def test_expected_return_info_falls_back_to_the_params_note():
    run = {"returns": None, "params": {"expected_return": {"target": "ret10_x", "status": "too_few", "note": "few weeks", "scored": 12}}}
    info = services.expected_return_info(run, "US")
    assert info["why"] == "few weeks" and info["scored"] == 12 and info["trusted"] is False


def test_app_js_parses_and_shows_the_new_numbers():
    subprocess.run(["node", "--check", str(APP_JS)], check=True)
    js = APP_JS.read_text()
    for needle in ("Expected 2-week return", "drawReturnModel(d);", "ob-dec", "x.ret10", "x.ret10_x", "jineeei observe --approve meta", "jineeei observe --approve returns",
                   "Hold 10 sessions per month"):
        assert needle in js, needle
