-- India quarterly results are now stored in rupees (results-comparision reports lakh).
-- Rows stored before this change were in lakh; drop them, the next Fundamentals run refills.
DELETE FROM quarterly_results WHERE market = 'IN' AND source = 'nse_results';
