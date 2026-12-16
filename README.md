# Project Jineeei — data platform (Phase 0)

> **Not financial advice.** Jineeei is a personal research project published as is. It paper-trades only: it never places
> orders (the Groww and Alpaca clients refuse order endpoints, and the AI manager has no broker client). Bring your own API
> keys in `.env` (see `.env.example`); none are included. Past results in tests or studies say nothing about future returns.
> Exchange data is not included: `tests/fixtures/` holds small hand-made samples in the exchanges' formats, plus a few trimmed
> XBRL facts from public company filings (source credited in each file).

Research and event-detection system for **two independent markets**, India (NSE) and the US
(NYSE/Nasdaq), each with whole-market daily data and its own point-in-time liquidity universe.
Phase 0 goal: **2 weeks of clean daily data, no gaps** (see `claude/jineeei-plan.md` in the Project).

## What runs

| When (IST) | Job | Collects |
|---|---|---|
| Mon–Fri 18:00, retry 21:00 | `jineeei collect-in` | Nifty 100 list → NSE EOD (OHLCV + delivery %) for all main-board equities → all NSE index closes → FII/DII flows → corporate actions → IN_LIQ universe → news and filings → gap check |
| Mon–Fri 19:00, retry 22:00 | `jineeei process-in` | Marks → paper lists → prediction test → features and market regime → Recommended pool + models → signals and baskets → forecast scoring |
| Tue–Sat 06:00, retry 09:00 | `jineeei collect-us` | US listing refresh (weekly) → Alpaca daily bars (raw + adjusted close) → US_LIQ universe → news → results/dividend dates → VIX → gap check |
| Tue–Sat 07:00, retry 10:00 | `jineeei process-us` | Same processing steps on the US data |
| every 15 min | `jineeei fundamentals-trickle` | India quarterly results, P/E, shareholding: one slow slice at a time |
| Sun 10:00 | `jineeei reference` | NSE holiday calendar, Nifty 100, US instrument master |
| Daily 23:30 | `scripts/backup.sh` | Compressed DB dump, 14 days kept; optional copy to `BACKUP_COPY_TO` |

Every run is logged in `ingest_runs`. Each collector **catches up** on any missing day in the last 10,
so a missed evening heals itself. The gap check alerts on Telegram when anything is missing.

## Data sources (all free)

| Data | Source | Notes |
|---|---|---|
| NSE OHLCV + delivery | `sec_bhavdata_full_DDMMYYYY.csv` (nsearchives) | No login. Stores EQ/BE/BZ series for the whole market to avoid survivorship bias. |
| NSE indices | `ind_close_all_DDMMYYYY.csv` | Benchmarks (NIFTY 100 etc.), P/E, P/B |
| FII/DII | `nseindia.com/api/fiidiiTradeReact` | Latest day only → history accumulates from first run |
| NSE holidays / Nifty 100 | NSE holiday-master API, `ind_nifty100list.csv` | |
| US instrument master | Alpha Vantage `LISTING_STATUS` (active + delisted) | 2 calls/week on the free key. Filters to common stock (incl. ADRs); drops units, warrants, preferreds, ETFs |
| US live prices | Alpaca Market Data, real-time IEX feed (free plan) | Trades page refresh and trades-watch-us: latest IEX trade (else a tight quote mid), labelled "live (IEX)"; a stock with no fresh IEX print falls back to the delayed consolidated feed, labelled "15+ min late". `config/us_live.toml`; keys in `.env` only. |
| US daily bars | Alpaca Market Data, free plan | All US common stocks (~5–6k) + pinned list in `config/universe_us.csv` (SPY, QQQ, sector ETFs, Indian ADRs). History from 2016. |

## Universes (per market, point-in-time)

| Market | Universe | Rule | Use |
|---|---|---|---|
| India | `IN_LIQ` | NSE EQ, close ≥ ₹50, top 500 by 20-day avg traded value | Swing/delivery candidates |
| India | `NIFTY100` | NSE constituent list | Reference, benchmark |
| US | `US_LIQ` | Common stock, close ≥ $5, top 1000 by 20-day avg traded value | Swing candidates |
| US | `US_BENCH`, `US_ADR` | `config/universe_us.csv` | Benchmarks, sector regime, India cross-market signal |

Snapshots are stored per day in `universe_snapshots`, using only data up to that day, so
backtests include stocks that later fell out or delisted. Thresholds live in `src/jineeei/universes.py`.

## Storage

| Data | Rows | Size |
|---|---|---|
| NSE whole market, 2021→ (prices, delivery, indices) | ~3,000/day × ~1,450 days | ~1–1.5 GB raw, a few hundred MB compressed |
| US whole market, 2016→ (incl. delisted) | ~6,000/day × ~2,700 days ≈ 16M | ~3–4 GB raw, ~1 GB compressed |
| Universe snapshots | 1,500/day | under 300 MB |

## Windows PC setup (WSL2) — current server

Runs the same Linux stack inside WSL2 Ubuntu 24.04 with systemd. From an **elevated PowerShell**
in the extracted repo folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\windows\setup-windows.ps1 -RepoUrl git@github.com:<owner>/<repo>.git
```

The script is safe to re-run. The first run may stop twice: once to **reboot** after installing
WSL, and possibly once to **open Ubuntu from the Start menu** and create a Linux user. Re-run
with the same arguments each time. It then:

| Step | What it does |
|---|---|
| WSL + Ubuntu 24.04 | Installs, enables systemd |
| `.wslconfig` | WSL gets 16 GB RAM (`-WslMemory`) and 8 GB swap (`-WslSwap`), disables idle shutdown (see Memory below) |
| Server setup | Runs `setup_server.sh` inside Ubuntu (Docker, TimescaleDB, Grafana, timers, deploy key) |
| Backups | Nightly 23:30 IST dump, copied to `OneDrive\jineeei-backups` (or `-BackupDir`) |
| Keep-alive task | Starts WSL at logon; `-RunAtStartup` starts it at boot (asks for your password) |
| Power / updates | No sleep on AC; update restarts only 00:00–06:00 and never while signed in |

After setup:
- Grafana: http://localhost:3000 (password printed at the end)
- Config: `wsl -d Ubuntu-24.04 -u root -- nano /opt/jineeei/.env`
- Updates: `wsl -d Ubuntu-24.04 -u root -- bash /opt/jineeei/scripts/update.sh`
- Lock the PC (Win+L) rather than signing out, unless you used `-RunAtStartup`.

**Know when the PC is down:** create two free checks at healthchecks.io and put their URLs in
`HEALTHCHECK_URL_IN` / `HEALTHCHECK_URL_US`. Schedules: `30 19,22 * * 1-5` and
`30 4,7 * * 2-6`, time zone Asia/Kolkata, grace 1 hour. Connect healthchecks.io to the same
Telegram chat. If a job doesn't run (PC off, WSL stopped), you get an alert.

### Memory (what the server needs)

On 24 Nov 2026 the server ran out of memory: WSL had 8 GB with a full 4 GB swap, the web process grew to 7 GB and was killed, and Postgres reported
`could not resize shared memory segment ... No space left on device` (Docker's 64 MB `/dev/shm`). The settings now are:

- **`%USERPROFILE%\.wslconfig`**: `memory=16GB`, `swap=8GB` (the setup script writes them; to apply by hand edit the file, then `wsl --shutdown` in PowerShell and start Ubuntu again). Needs a PC with at least 24 GB of RAM; with 16 GB use `memory=12GB`.
- **`docker-compose.yml`**: the database container has `shm_size: "1g"` and `max_parallel_workers_per_gather=1`. Apply with `docker compose up -d db`.
- **`jineeei-web.service`**: `MemoryMax=3G`, `Restart=on-failure`. The page never runs a study; the Research tabs show the last stored run and "Run" queues it for `jineeei-jobrunner.service`, which runs one job at a time.

## Linux server setup (Ubuntu 22.04/24.04, always-on)

```bash
sudo bash scripts/setup_server.sh git@github.com:<owner>/<repo>.git
```
Installs Docker (TimescaleDB + Grafana, both on 127.0.0.1 only), a `jineeei` system user with a
read-only deploy key, a venv, the schema, and the systemd timers. Then edit `/opt/jineeei/.env`:
Alpaca keys and Telegram bot token/chat id.

Updates after Claude pushes: `sudo bash /opt/jineeei/scripts/update.sh`

Grafana: `ssh -L 3000:127.0.0.1:3000 you@server` → http://localhost:3000 → *Jineeei — Data health*.

## Backfill (5+ years for Phase 1)

```bash
cd /opt/jineeei && sudo -u jineeei .venv/bin/jineeei nse-eod --from 2021-01-01   # ~2 files per day at 1 req/s ≈ 45 min
sudo -u jineeei .venv/bin/jineeei us-reference                                   # needs ALPHAVANTAGE_API_KEY
sudo -u jineeei .venv/bin/jineeei us-eod --from 2016-01-01 --include-delisted     # ~5k requests ≈ 30 min
sudo -u jineeei .venv/bin/jineeei universe --from 2016-01-01                      # point-in-time universes
```
(On Windows prefix with `wsl -d Ubuntu-24.04 -u jineeei --exec` and use `/opt/jineeei/.venv/bin/jineeei`.)

Known limits: delisted US stocks are included only where Alpaca still has their bars, and a
ticker reused by a new company is only collected for the current company. Indian prices are not
yet split/bonus-adjusted (Phase 1 adds NSE corporate actions); US has `adj_close`.
Re-running is safe (upserts). Holidays and not-yet-published days are logged as `not_published`.
Muhurat (Diwali) sessions aren't on the regular calendar: `jineeei nse-eod --date YYYY-MM-DD`.

## Dashboard — http://localhost:8080

`jineeei-web.service` runs a local web app (installed and started by `setup_server.sh` /
`update.sh`). On the Windows PC just open http://localhost:8080 in any browser.

| Page | What it's for |
|---|---|
| Overview | Goal and targets (`config/goals.toml`), phase gates, Phase 0 clean-session streak per market, latest collector runs |
| Markets | Per market: benchmark, breadth, gainers/losers, 52-week highs; FII/DII (India); sector ETFs (US) |
| Stock | Any symbol: adjusted candlesticks + volume, delivery % (India), corporate actions, 52-week stats |
| Research | Next buy · paper test (weekly algo list saved before the outcome is known, your own subset of it, a random control, all tracked to real exits and compared); Movers study (can a rule pick the stocks that rise 10%+ in a month? base rate, fingerprint, 10 rules with take-profit/stop and costs, fit/check split, luck band); event-study runner (52-week high × volume, holding period, delivery filter) with a luck band; research-check report |
| Data | Gap checks, rows per day, collector runs, table sizes; buttons to run whitelisted jobs with live logs |
| Signals | Today's screen hits, clearly marked unvalidated until a rule passes Phase 1–2 |
| Orders | Locked; lists what must be true before Phase 3 |

Security: binds to 127.0.0.1; rejects non-localhost Host headers (DNS rebinding); starting a job
needs a custom header + localhost Origin (no cross-site requests); read-only DB session for
pages; jobs are a fixed whitelist; strict CSP (scripts only from the app itself).

**Grafana** (localhost:3000) is a general-purpose time-series dashboard tool. It showed the
same data-health panels; the dashboard above replaces it for daily use. It's optional — stop it
with `docker compose stop grafana` to save memory.

## Research

**Check that the data can be analysed** (about a minute; read-only):
```bash
sudo -u jineeei /opt/jineeei/.venv/bin/jineeei research-check --years 3 --save /tmp/research-check.txt
```
For each market it loads the liquid universe, adjusts for splits/bonuses, builds features
(52-week high, volume ratio, delivery %), screens the latest day and runs one event study with
a placebo comparison. Anything that blocks analysis is listed under "Problems".

**Adjusted prices without a corporate-actions feed:** NSE's `PREV_CLOSE` on an ex-date is already
adjusted, so `close / prev_close` is the true daily return for Indian stocks; US uses Alpaca's
adjusted close. `jineeei.research.data.prices()` returns both as `ret` and `adj_close`.

**Notebooks** (VS Code with the WSL extension, as your own Linux user):
```bash
cd /opt/jineeei && sudo -u jineeei .venv/bin/pip install -q -e '.[notebook]'
sudo bash /opt/jineeei/scripts/research_access.sh <your-linux-user>   # read-only DB login
mkdir -p ~/research && cp /opt/jineeei/notebooks/00_data_tour.ipynb ~/research/
```
Open `~/research` in VS Code (WSL: Ubuntu-24.04), pick `/opt/jineeei/.venv/bin/python` as the
kernel. The `research_ro` role can read everything and change nothing.

```python
from jineeei.research import data
px = data.prices("IN", "2024-01-01", universe="IN_LIQ")      # one row per stock per day
data.universe("US")                                          # today's US_LIQ, ranked
data.index_closes(start="2021-01-01"); data.fii_dii()
```

## Commands

```
jineeei migrate | reference | us-reference | nse-eod [--date D | --from A --to B] [--force]
jineeei nse-fiidii | us-eod [--from A --to B] [--include-delisted]
jineeei universe [--market IN|US|all] [--from A] | check-gaps [--market IN|US|all] [--days 30]
jineeei research-check [--years 3] [--save FILE] | web [--port 8080]
jineeei paper [--market IN|US|all] [--create auto|now|no]   # nightly inside daily-in / daily-us
jineeei movers [--market IN|US|all] [--years 5] [--target 0.10] [--stop 0.05] [--top 5] [--horizon 20] [--save DIR]
jineeei nse-corp-actions [--from A] | nse-equity-list
jineeei collect-in | process-in | collect-us | process-us | daily-in | daily-us [--notify-ok]
```

## Schema (db/migrations/)

`instruments` (with asset type, exchange, listing/delisting dates), `universe_members` (dated
reference lists), `universe_snapshots` (daily liquidity universes), `market_holidays`,
`ohlcv_daily` (hypertable), `nse_delivery_daily`, `index_daily`, `fii_dii_flows`, `ingest_runs`,
`gap_reports`.
Works on plain Postgres; becomes hypertables with compression on TimescaleDB.

## Development

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e '.[dev]'
pytest                                   # parser tests
JINEEEI_TEST_ADMIN_URL=postgresql://user:pw@127.0.0.1:5432/postgres pytest   # + DB tests
# faster (pytest-xdist, template databases; see docs/test-speed-baseline-2026-11-04.md):
scripts/test.sh fast                     # everyday: skips the 30 `slow` tests (tests/slow_tests.txt), 2 workers
scripts/test.sh full                     # before a push to main: everything (was 46 min, now about 18)
```

## Security notes
DB and Grafana bind to localhost; Grafana reads through a `grafana_ro` role; secrets live only in
`.env` (mode 600, git-ignored); services run as an unprivileged user under systemd sandboxing
(`ProtectSystem=strict`, no capabilities). No broker credentials are needed for Phase 0.
Nothing listens on the network: every connection is outbound, so no inbound firewall rules are needed.

Restore a backup: see the header of `scripts/backup.sh` (TimescaleDB pre/post restore steps).

## Licence
No licence is granted: all rights reserved. You may read the code and fork it on GitHub under GitHub's terms; any other copying or reuse needs permission.
