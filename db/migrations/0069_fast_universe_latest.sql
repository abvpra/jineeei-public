-- v_universe_latest took ~12 s on 5 million snapshot rows (it ran a "latest date of this universe" sub-query for every row of the table), and the
-- Data page, the fundamentals status and many other readers go through it. The latest date of each universe is now looked up once per universe
-- from the primary key (universe, as_of, instrument_id), so the view answers in milliseconds. Same columns, same rows.
CREATE OR REPLACE VIEW v_universe_latest AS
WITH RECURSIVE u(universe) AS (
    (SELECT universe FROM universe_snapshots ORDER BY universe LIMIT 1)
    UNION ALL
    SELECT (SELECT universe FROM universe_snapshots WHERE universe > u.universe ORDER BY universe LIMIT 1) FROM u WHERE u.universe IS NOT NULL
), latest AS (
    SELECT u.universe, (SELECT max(m.as_of) FROM universe_snapshots m WHERE m.universe = u.universe) AS as_of FROM u WHERE u.universe IS NOT NULL
)
SELECT s.universe, s.as_of, s.rank, s.avg_traded_value, i.*
FROM latest l
JOIN universe_snapshots s ON s.universe = l.universe AND s.as_of = l.as_of
JOIN instruments i ON i.id = s.instrument_id;
