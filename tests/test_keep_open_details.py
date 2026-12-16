"""A soft refresh (fresher data in the background) must not close the panels the reader opened (Data page, 16 Dec)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src/jineeei/web/static/js"


def _funcs() -> str:
    core = (JS / "00-core.js").read_text()
    a = core.index("function detailsKey(d)")
    b = core.index("let softTimer = null;")
    return core[a:b]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_open_panels_are_matched_by_section_and_summary_without_the_numbers():
    script = _funcs() + r"""
function el(summary, host, open) {
  const s = { textContent: summary };
  const d = { open, querySelector: () => s, parentElement: { closest: () => host } };
  return d;
}
const sched = { id: "sched", dataset: {} };
const before = [el("What each number is made of · India data 93% complete · US data 95% complete", sched, true),
                el("log tail", { id: "", dataset: { sec: "runs" } }, false)];
const keys = openDetailsKeys({ querySelectorAll: () => before.filter((d) => d.open) });
const after = [el("What each number is made of · India data 94.1% complete · US data 95% complete", sched, false),
               el("log tail", { id: "", dataset: { sec: "runs" } }, false),
               el("What each number is made of · India data 94% complete", { id: "other", dataset: {} }, false)];
reopenDetails({ querySelectorAll: () => after.filter((d) => !d.open) }, keys);
console.log(JSON.stringify(after.map((d) => d.open)));
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout.strip()
    assert json.loads(out) == [True, False, False]  # the same panel reopens though its number moved; others stay closed


def test_the_router_reopens_panels_after_a_soft_rebuild():
    r = (JS / "99-router.js").read_text()
    assert re.search(r"const keepOpen = soft \? openDetailsKeys\(m\) : null;", r)
    assert r.count("reopenDetails(main(), keepOpen)") == 2
