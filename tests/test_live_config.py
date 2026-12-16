"""The live config files carry the owner-approved settings of 24 Nov 2026 (the other tests read a frozen copy of exits.toml)."""

import tomllib

from jineeei.config import CONFIG_DIR
from jineeei.research import exits


def test_the_live_exits_config_runs_p_hold_in_both_markets_and_for_new_paper_lists():
    raw = tomllib.loads((CONFIG_DIR / "exits.toml").read_text())
    for m in ("IN", "US"):
        assert raw[m]["policy"] == "p_hold" and raw[m]["version"] == 2
    assert raw["paper"]["exits"] == "p_hold"
    assert raw["p_hold"]["gain"] == 0.10 and raw["p_hold"]["months"] == 3
    cfg = exits.load_config(CONFIG_DIR / "exits.toml", "IN")
    assert cfg["policy"] == "p_hold" and cfg["version"] == 2


def test_the_india_mark_weights_use_momentum_and_drop_low_vol_and_dii_while_the_us_weights_stay():
    raw = tomllib.loads((CONFIG_DIR / "marks.toml").read_text())
    w = raw["weights"]
    assert (w["momentum"], w["low_vol"], w["dii"]) == (30, 0, 0)
    from jineeei.research import marks

    us = marks.weights("US")  # the US table inherits [weights]: it pins momentum 20 and low_vol 5, as before the India change
    assert us["momentum"] == 20 and us["low_vol"] == 5
    assert marks.weights("IN")["momentum"] == 30 and "dii" in marks.weights("IN") and marks.weights("IN")["dii"] == 0
