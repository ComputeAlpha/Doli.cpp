-- 0008: agent sessions over the OpenAI-compatible endpoint (V0 follow-up).
--
--   * runs.session_of: for runs with source 'api', the id of the first run
--     of the agent conversation it continues (its own id for the first).
--     The server links a request to the earlier answer it carries (the first
--     tool call's id, or the answer text), as it does to restore reasoning;
--     the link is kept in memory, so a restart starts new sessions. Rounds
--     (runs.round) count the request's assistant messages, plus one.

ALTER TABLE runs ADD COLUMN session_of bigint;
CREATE INDEX runs_session ON runs (session_of, id) WHERE session_of IS NOT NULL;
