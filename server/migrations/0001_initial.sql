-- 0001: every table in spec 7.7.
--
-- Ids are bigint identities. Timestamps are timestamptz. Free-form structured
-- fields (sampler settings, timings, tool calls, citations) are jsonb, so
-- their shape can grow without a migration; the HTTP contract (M2.5) fixes it.
--
-- Not here on purpose:
--   * HNSW on chunks.embedding and GIN on chunks.tsv: how they are scoped by
--     project is open item P2-d, decided in M2.3 with its own migration.
--   * chunks.tsv is filled at ingest (M2.3), which also picks the text
--     search configuration.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE projects (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name        text NOT NULL,
  description text NOT NULL DEFAULT '',
  settings    jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at  timestamptz NOT NULL DEFAULT now(),
  updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE documents (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id   bigint NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  path         text NOT NULL,
  content_hash text NOT NULL,
  token_count  integer NOT NULL DEFAULT 0,
  line_count   integer NOT NULL DEFAULT 0,
  front_matter jsonb NOT NULL DEFAULT '{}'::jsonb,
  status       text NOT NULL DEFAULT 'pending'
               CHECK (status IN ('pending', 'indexing', 'ready', 'error')),
  error        text,
  created_at   timestamptz NOT NULL DEFAULT now(),
  updated_at   timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, path)
);

CREATE TABLE chunks (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  document_id  bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal      integer NOT NULL,
  heading_path text[] NOT NULL DEFAULT '{}',
  line_start   integer NOT NULL,
  line_end     integer NOT NULL,
  token_count  integer NOT NULL DEFAULT 0,
  text         text NOT NULL,
  tsv          tsvector,
  embedding    vector(1024),
  UNIQUE (document_id, ordinal),
  CHECK (line_end >= line_start)
);

CREATE TABLE prompt_versions (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name       text NOT NULL,          -- 'persona', 'tools', 'summarise', ...
  body       text NOT NULL,
  active     boolean NOT NULL DEFAULT false,
  note       text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now()
);
-- At most one active version per prompt name.
CREATE UNIQUE INDEX prompt_versions_one_active ON prompt_versions (name) WHERE active;

CREATE TABLE chats (
  id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id         bigint REFERENCES projects(id) ON DELETE CASCADE,  -- NULL: ad hoc chat
  title              text NOT NULL DEFAULT '',
  context_mode       text NOT NULL DEFAULT '64k' CHECK (context_mode IN ('32k', '64k', '128k')),
  web_search_enabled boolean NOT NULL DEFAULT false,
  created_at         timestamptz NOT NULL DEFAULT now(),
  updated_at         timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX chats_project ON chats (project_id, updated_at DESC);

-- One generation (one engine `generate` job). Several runs can belong to one
-- assistant turn when the agent loop calls tools.
CREATE TABLE runs (
  id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  chat_id           bigint REFERENCES chats(id) ON DELETE SET NULL,
  prompt_version_id bigint REFERENCES prompt_versions(id) ON DELETE SET NULL,
  engine_run_id     text UNIQUE,     -- the engine's run record id (--runs DIR/<id>)
  engine_build      text NOT NULL DEFAULT '',
  seed              bigint,
  sampler           jsonb NOT NULL DEFAULT '{}'::jsonb,
  plan_id           text,
  context_mode      text,
  stop_reason       text,
  prompt_tokens     integer,
  output_tokens     integer,
  timings           jsonb NOT NULL DEFAULT '{}'::jsonb,
  trace_path        text,
  created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX runs_chat ON runs (chat_id, created_at);
CREATE INDEX runs_created ON runs (created_at DESC);

CREATE TABLE messages (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  chat_id    bigint NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
  role       text NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
  content    text NOT NULL DEFAULT '',
  reasoning  text,
  tool_calls jsonb,
  citations  jsonb,
  pinned     boolean NOT NULL DEFAULT false,  -- history summary (spec 7.6)
  run_id     bigint REFERENCES runs(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_chat ON messages (chat_id, id);

CREATE TABLE run_aggregates (
  run_id               bigint PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
  expert_hist          jsonb NOT NULL DEFAULT '{}'::jsonb,
  loop_stats           jsonb NOT NULL DEFAULT '{}'::jsonb,
  throughput_breakdown jsonb NOT NULL DEFAULT '{}'::jsonb,
  computed_at          timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE eval_cases (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name       text NOT NULL UNIQUE,
  category   text NOT NULL,          -- retrieval, tool_use, formatting, refusal, ...
  project_id bigint REFERENCES projects(id) ON DELETE SET NULL,
  input      jsonb NOT NULL,
  expected   jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE eval_results (
  id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  case_id           bigint NOT NULL REFERENCES eval_cases(id) ON DELETE CASCADE,
  engine_build      text NOT NULL,
  prompt_version_id bigint REFERENCES prompt_versions(id) ON DELETE SET NULL,
  run_id            bigint REFERENCES runs(id) ON DELETE SET NULL,
  config            jsonb NOT NULL DEFAULT '{}'::jsonb,  -- e.g. KV precision for the A/B
  passed            boolean NOT NULL,
  score             double precision,
  output            text NOT NULL DEFAULT '',
  details           jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX eval_results_case ON eval_results (case_id, created_at DESC);

CREATE TABLE settings (
  key        text PRIMARY KEY,
  value      jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
