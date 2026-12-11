-- 0002: serving core (M2.1).
--
--   * chats.reasoning_effort: per-chat override of the spec 8.3 policy
--     (NULL: the settings default for the chat type).
--   * messages.status / error: how an assistant turn ended. A cancelled or
--     failed turn keeps what was generated.
--   * images: uploads attached to user messages. The original file is kept;
--     the engine gets it decoded and resized (width/height/tokens are the
--     resized values).
--   * runs: what kind of run it is, the replay link, prefix reuse, the
--     reasoning effort, the error of a failed run and the trace index
--     (frames start at frames_offset; frame_count whole frames).

ALTER TABLE chats ADD COLUMN reasoning_effort text;

ALTER TABLE messages
  ADD COLUMN status text NOT NULL DEFAULT 'complete'
    CHECK (status IN ('complete', 'cancelled', 'error')),
  ADD COLUMN error text;

CREATE TABLE images (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  message_id bigint NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  ordinal    integer NOT NULL,
  mime       text NOT NULL,
  width      integer NOT NULL,
  height     integer NOT NULL,
  tokens     integer NOT NULL,
  bytes      integer NOT NULL,
  data       bytea NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (message_id, ordinal)
);

ALTER TABLE runs
  ADD COLUMN kind text NOT NULL DEFAULT 'chat' CHECK (kind IN ('chat', 'replay', 'eval')),
  ADD COLUMN replay_of bigint REFERENCES runs(id) ON DELETE SET NULL,
  ADD COLUMN reused_tokens integer,
  ADD COLUMN reasoning_effort text,
  ADD COLUMN error text,
  ADD COLUMN frame_count integer,
  ADD COLUMN frames_offset integer;
CREATE INDEX runs_replay_of ON runs (replay_of) WHERE replay_of IS NOT NULL;
