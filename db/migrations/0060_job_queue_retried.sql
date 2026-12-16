-- A job that was running when the job runner was stopped (an update, a restart) is put back in the queue once. This marks the row that has had its
-- one retry, so a job that keeps killing the runner is failed the second time instead of looping.
ALTER TABLE job_queue ADD COLUMN IF NOT EXISTS retried BOOLEAN NOT NULL DEFAULT FALSE;
