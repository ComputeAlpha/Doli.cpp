-- 0007: several models (qwen4_spec 4, 11; Q7). The server serves one model
-- profile at a time (config `model`); the data records which one.
--
--   * settings: model keys (sampler, max_tokens, context_mode, drafter,
--     kv_precision, reasoning_effort, vision) are stored per profile; the
--     others keep profile ''. Rows written before this migration were
--     Inkling 2 Mini's.
--   * chats: the context mode is any model's mode name; a chat is not tied
--     to a model and continues under another with a full prefill.
--   * runs and assistant messages record the model that produced them, and
--     runs their source: Doli's interface ('web') or the OpenAI-compatible
--     endpoint ('api', V0).
--   * prompt_versions: a version may belong to one profile (NULL: every
--     model). At most one active version per name and profile.
--   * eval_runs record the model; eval results keep it in config as well.

ALTER TABLE settings ADD COLUMN profile text NOT NULL DEFAULT '';
UPDATE settings SET profile = 'inkling-2-mini'
  WHERE key IN ('sampler', 'max_tokens', 'context_mode', 'drafter', 'kv_precision', 'reasoning_effort', 'vision');
ALTER TABLE settings DROP CONSTRAINT settings_pkey, ADD PRIMARY KEY (profile, key);

ALTER TABLE chats DROP CONSTRAINT chats_context_mode_check;
ALTER TABLE chats ADD CONSTRAINT chats_context_mode_check
  CHECK (context_mode IN ('32k', '64k', '128k', '256k', '1m'));

ALTER TABLE runs
  ADD COLUMN model_id text,
  ADD COLUMN source text NOT NULL DEFAULT 'web' CHECK (source IN ('web', 'api'));
UPDATE runs SET model_id = 'inkling-2-mini';
CREATE INDEX runs_model ON runs (model_id, created_at DESC);

ALTER TABLE messages ADD COLUMN model_id text;
UPDATE messages SET model_id = 'inkling-2-mini' WHERE role = 'assistant';

ALTER TABLE prompt_versions ADD COLUMN profile text;
DROP INDEX prompt_versions_one_active;
CREATE UNIQUE INDEX prompt_versions_one_active ON prompt_versions (name, coalesce(profile, '')) WHERE active;

ALTER TABLE eval_runs ADD COLUMN model_id text;
UPDATE eval_runs SET model_id = 'inkling-2-mini';
