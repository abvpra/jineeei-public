-- The spot-check can record the correct sentiment as well as the correct type, so sentiment accuracy is measured too.
ALTER TABLE news_label_checks ADD COLUMN IF NOT EXISTS correct_sentiment SMALLINT CHECK (correct_sentiment BETWEEN -2 AND 2);
