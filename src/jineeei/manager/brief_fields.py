"""Every field name the manager's brief and stock fact pack can carry, by section. `config/manager_prompt.md` ("## How this system works") explains each of
them in backticks, and tests/test_round3_manager.py checks both ways: a name here that the prompt does not explain fails, a backticked name in that part of the
prompt that is not here fails, and a name here that no builder in brief.py / research_facts.py / the pool ranking writes fails. Add a field to a builder:
add it here and explain it in the prompt (the file is a cached prefix: keep the sentence short)."""

from __future__ import annotations

COMMON = ["v", "market", "generated_at", "currency", "rules", "gaps", "trimmed", "part", "parts", "part_sections", "status", "why", "note", "as_of", "age_days", "untrusted_text"]

FIELDS: dict[str, list[str]] = {
    "data": ["headline", "pct", "through", "sessions", "worst", "problems", "areas", "blocked", "item", "label", "text", "missing_n", "missing_first", "lost_n", "fillable"],
    "market": ["last_session", "index", "close", "chg_1d_pct", "chg_5d_pct", "chg_20d_pct", "forecast", "stale", "world", "key", "name", "date", "chg_1d", "chg_5d", "unit"],
    "recommended": ["run", "id", "created_at", "order", "driver_warning", "stage_excluded", "rows", "rank", "symbol", "sector", "lanes", "lane", "stage", "stage_why", "entry_hint",
                    "action", "limit", "valid_sessions", "evaluator", "verdict", "mark", "reds", "ambers", "supports", "model", "ensemble_pct", "agree", "voters", "chance", "raw",
                    "shown", "calibrated", "exp", "mean", "q10", "q50", "q90", "score", "weak"],
    "before_the_rally": ["ran", "gate", "passed", "failed_checks", "reason", "held_out_from", "base_hit", "held_out_model", "held_out_random", "weeks", "hit_rate", "net_mean", "top",
                         "chance_pct", "days_to_event"],
    "prediction_test": ["horizon_sessions", "window", "run_date", "hit_band", "rank_ic", "ic_band", "factors_that_help", "factors_that_hurt", "factor", "ic", "t", "positive_days_pct"],
    "verdicts": ["studies", "study", "never_run", "other_studies", "lanes", "lane", "kind", "closed", "open_proposals", "headline", "ran"],
    "paper_record": ["groups", "p_hold", "detail", "by_stage", "no_stage", "by_list", "list", "exit", "lists", "algo", "control", "benchmark", "since", "picks", "open", "avg", "win",
                     "target", "stop", "mtm_avg", "hit", "hit_of", "under_water", "worst_open_dd"],
    "system_numbers": ["paper_by_stage", "lane_results", "ranking_track_record", "stopped", "target_hit", "paper_avg", "control_avg", "diff", "universe_avg", "run_as_of", "limit_scorecard"],
    "exit_evidence": ["exit_study", "observation", "paper", "available", "facts"],
    "catalysts": ["optional_context", "target_session", "tomorrow", "already_moved", "movers_as_of", "movers_explained", "type", "direction", "bucket", "amount", "when", "published",
                  "mat_rev_pct", "mat_mcap_pct", "moved_pct", "past", "side", "ret", "rel_ret", "cause", "big"],
    "my_book_screens": ["universe", "buckets"],
    "manager": ["accounting", "start_capital", "cash", "available_cash", "reserved_for_pending_buys", "equity", "cash_pct", "open", "realised", "unrealised", "positions",
                "pending_orders", "new_buys_this_week", "limits", "closed_trades", "performance", "review_notes", "decisions"],
    "get_stock": ["facts", "manager_position", "next_results", "date", "confirmed", "sessions_ahead", "hold_sessions", "inside_hold", "buy_zone", "floor", "buy_up_to", "sell_from",
                  "ceiling", "range_stop", "price", "in_buy_zone", "left_out", "window_sessions", "setups", "half_pullback", "state", "level", "jump_pct", "sessions_since", "low_break",
                  "reclaimed", "eve_rally", "applies"],
}


def all_names() -> set[str]:
    return set(COMMON) | {n for names in FIELDS.values() for n in names} | set(FIELDS)
