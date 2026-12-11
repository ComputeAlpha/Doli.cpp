-- 0003: agent loop and tools (M2.2).
--
--   * messages of one assistant turn: every round's assistant message and
--     every tool result point at the user message that started the turn
--     (turn_of) and carry their round. Tool messages name their call and
--     keep the structured result (tool_result) next to the text the model
--     saw (content).
--   * history summaries (spec 7.6) are pinned system messages; a summary
--     stands for every message of the chat up to summary_through.
--   * runs: round, turn, and every prompt version used (persona, tools,
--     summary). A summarisation is a run of kind 'summary'.
--   * table_query (spec 7.5, P2-a): tables a project can query, and the
--     login role each project's queries run as.

ALTER TABLE messages
  ADD COLUMN turn_of bigint,
  ADD COLUMN round integer,
  ADD COLUMN tool_call_id text,
  ADD COLUMN tool_name text,
  ADD COLUMN tool_result jsonb,
  ADD COLUMN summary_through bigint;
CREATE INDEX messages_pinned ON messages (chat_id, id) WHERE pinned;

ALTER TABLE runs DROP CONSTRAINT runs_kind_check;
ALTER TABLE runs
  ADD CONSTRAINT runs_kind_check CHECK (kind IN ('chat', 'replay', 'eval', 'summary')),
  ADD COLUMN turn_of bigint,
  ADD COLUMN round integer,
  ADD COLUMN prompt_versions jsonb NOT NULL DEFAULT '{}'::jsonb;

CREATE TABLE project_tables (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id  bigint NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  name        text NOT NULL,                 -- the SQL table name in the project's schema
  source      text NOT NULL CHECK (source IN ('csv', 'markdown')),
  source_name text NOT NULL DEFAULT '',      -- file name, or document path and table ordinal
  document_id bigint REFERENCES documents(id) ON DELETE CASCADE,
  columns     jsonb NOT NULL,                -- [{name, type, source_name}]
  row_count   bigint NOT NULL DEFAULT 0,
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, name)
);

-- The schema and login role of each project's table_query sandbox. The
-- password never leaves the server; the role can only read its schema.
CREATE TABLE table_query_roles (
  project_id bigint PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
  schema     text NOT NULL UNIQUE,
  role       text NOT NULL UNIQUE,
  password   text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
