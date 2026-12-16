-- P/E typed in by hand for stocks the collectors have no P/E for. The latest entry on or before
-- a day wins; a row with pe NULL means "removed". Used only where the stock has no P/E of its own
-- and is not loss-making, so real data always takes over once it exists.
CREATE TABLE IF NOT EXISTS manual_pe (
    market      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    entered_on  DATE NOT NULL DEFAULT CURRENT_DATE,
    pe          NUMERIC(10,2) CHECK (pe IS NULL OR (pe > 0 AND pe < 1000)),
    PRIMARY KEY (market, symbol, entered_on)
);
