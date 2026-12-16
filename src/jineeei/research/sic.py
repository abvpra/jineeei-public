"""US sector names: SEC's SIC code (two-digit major group, plus the description for the groups that mix sectors) to a GICS-like sector name.

The SEC feed stores a company's sector as "SIC 73" and its industry as the SIC description ("Services-Prepackaged Software"). A raw code means
nothing on a page, and groups like SIC 28 (pharmaceuticals and chemicals) or SIC 73 (software and staffing) mix sectors. `sector_name` turns the
pair into one of the eleven GICS-style names; `label` converts a stored "SIC nn" and leaves any other sector text (every Indian sector, and any
US row that already carries a name) as it is. Peers are matched on the industry text, which is the four-digit SIC description.
"""

from __future__ import annotations

import re

IT, HC, FIN, EN, IND = "Information Technology", "Health Care", "Financials", "Energy", "Industrials"
CD, CS, MAT, UT, RE, COM = "Consumer Discretionary", "Consumer Staples", "Materials", "Utilities", "Real Estate", "Communication Services"
OTHER = "Other"

# two-digit SIC major group -> sector
GROUP: dict[str, str] = {
    **dict.fromkeys(["01", "02", "07", "08", "09", "20", "21", "51", "54"], CS),
    **dict.fromkeys(["10", "14", "24", "26", "28", "30", "32", "33"], MAT),
    **dict.fromkeys(["12", "13", "29", "46"], EN),
    **dict.fromkeys(["15", "16", "17", "34", "35", "40", "41", "42", "43", "44", "45", "47", "50", "76", "81", "87", "89"], IND),
    **dict.fromkeys(["22", "23", "25", "31", "37", "39", "52", "53", "55", "56", "57", "58", "59", "70", "72", "75", "79", "82"], CD),
    **dict.fromkeys(["27", "48", "78"], COM),
    **dict.fromkeys(["36", "38", "73"], IT),
    **dict.fromkeys(["60", "61", "62", "63", "64", "67"], FIN),
    **dict.fromkeys(["80", "83"], HC),
    "49": UT, "65": RE, "99": OTHER,
}

# (group, description pattern) -> sector, for the groups that mix sectors; the first match wins
OVERRIDES: list[tuple[str, str, str]] = [
    ("28", r"pharm|biolog|medicinal|diagnostic|in vitro|vitamin", HC),
    ("28", r"soap|perfume|cosmetic|toilet", CS),
    ("35", r"computer|office|semiconductor|electronic|calculat|storage", IT),
    ("36", r"household|appliance", CD),
    ("37", r"aircraft|ship|boat|railroad|missile|space|guided", IND),
    ("38", r"medical|surgical|dental|ophthalm|x-ray|electromedical|orthopedic|laboratory", HC),
    ("47", r"travel", CD),
    ("49", r"refuse|sanitary|waste", IND),
    ("50", r"computer|software|electronic", IT),
    ("50", r"medical|drug|hospital|dental", HC),
    ("51", r"drug|proprietar", HC),
    ("53", r"variety", CS),
    ("59", r"drug", CS),
    ("67", r"real estate|reit", RE),
    ("73", r"advertis", COM),
    ("73", r"help supply|employment|detective|equipment rental|personnel|security", IND),
    ("87", r"research|biolog", HC),
]


def sector_name(sic: str | int | None, description: str | None = None) -> str | None:
    """The sector for a SIC code (any length; the first two digits decide) and its description; None when there is no code."""
    g = re.sub(r"\D", "", str(sic or ""))[:2].zfill(2) if sic not in (None, "") else ""
    if not g or g == "00":
        return None
    d = (description or "").lower()
    for grp, pat, sec in OVERRIDES:
        if g == grp and re.search(pat, d):
            return sec
    return GROUP.get(g, OTHER)


def label(sector: str | None, industry: str | None = None) -> str | None:
    """A stored sector as a name: "SIC 73" becomes its sector; anything else is returned unchanged."""
    if sector and (m := re.fullmatch(r"SIC\s*(\d{1,4})", sector.strip(), re.IGNORECASE)):
        return sector_name(m.group(1), industry) or sector
    return sector


def fix_stored(conn) -> int:
    """Rewrites every US fundamentals row whose sector is still a "SIC nn" code to its name (idempotent). Returns the rows changed."""
    n = 0
    for sec, ind in conn.execute("SELECT DISTINCT sector, industry FROM fundamentals WHERE market = 'US' AND sector ~ '^SIC'").fetchall():
        name = label(sec, ind)
        if name and name != sec:
            cur = conn.execute("UPDATE fundamentals SET sector = %s WHERE market = 'US' AND sector = %s AND industry IS NOT DISTINCT FROM %s", (name, sec, ind))
            n += cur.rowcount or 0
    conn.commit()
    return n
