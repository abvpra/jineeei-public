-- Earnings quality and cash burn (Evaluator B5/B6/B8, the banks-only Marks part "bank").
-- Amounts in the market's currency units (rupees / dollars); NPA ratios as filed.
ALTER TABLE quarterly_results
    ADD COLUMN IF NOT EXISTS other_income      NUMERIC(22,2),
    ADD COLUMN IF NOT EXISTS exceptional       NUMERIC(22,2),
    ADD COLUMN IF NOT EXISTS interest_earned   NUMERIC(22,2),
    ADD COLUMN IF NOT EXISTS interest_expended NUMERIC(22,2),
    ADD COLUMN IF NOT EXISTS advances          NUMERIC(22,2),
    ADD COLUMN IF NOT EXISTS gnpa_pct          NUMERIC(10,4),
    ADD COLUMN IF NOT EXISTS nnpa_pct          NUMERIC(10,4);

-- One row per company and quarter: operating cash flow less capital expenditure (US from SEC company facts;
-- quarters are derived from the year-to-date figures of the 10-Qs and the 10-K). available_on = the filing date.
CREATE TABLE IF NOT EXISTS quarterly_cashflow (
    market        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    period_end    DATE NOT NULL,
    period_start  DATE,
    ocf           NUMERIC(22,2),
    capex         NUMERIC(22,2),
    fcf           NUMERIC(22,2),
    available_on  DATE,
    source        TEXT NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (market, symbol, period_end)
);

ALTER TABLE features_daily ADD COLUMN IF NOT EXISTS mk_bank REAL;
