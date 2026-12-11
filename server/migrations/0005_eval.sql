-- 0005: evaluation runs (M2.4, spec 8.4).
--
--   * eval_runs: one run of the evaluation set; each configuration it
--     covers (e.g. f16 and q8_0 global KV for the A/B) has its own results.
--   * eval_results belong to a run; config holds the KV precision, context
--     mode and prompt versions the case ran with.
--   * Evaluation chats and the reference project are kept for inspection
--     but marked, so the chat and project lists leave them out.

CREATE TABLE eval_runs (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  status      text NOT NULL DEFAULT 'running'
              CHECK (status IN ('running', 'done', 'cancelled', 'failed')),
  request     jsonb NOT NULL DEFAULT '{}'::jsonb,  -- categories, cases, configs as asked
  set_version text NOT NULL DEFAULT '',            -- hash of the evaluation set
  summary     jsonb NOT NULL DEFAULT '{}'::jsonb,  -- per configuration: pass rates, citations, speed
  error       text,
  started_at  timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz
);
-- One run at a time.
CREATE UNIQUE INDEX eval_runs_one_running ON eval_runs ((true)) WHERE status = 'running';

ALTER TABLE eval_results ADD COLUMN eval_run_id bigint REFERENCES eval_runs(id) ON DELETE CASCADE;
CREATE INDEX eval_results_run ON eval_results (eval_run_id, case_id);

ALTER TABLE chats ADD COLUMN eval_run_id bigint REFERENCES eval_runs(id) ON DELETE CASCADE;
ALTER TABLE projects ADD COLUMN eval boolean NOT NULL DEFAULT false;
