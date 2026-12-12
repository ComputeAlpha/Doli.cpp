-- Run records follow their chat (decision 2026-12-11, M3.5): deleting a
-- chat deletes its runs (and their aggregates), and a replay goes with the
-- run it replayed. The server removes the runs' directories on disk
-- (store/retention.h). Runs of chats deleted before this migration, kept
-- until now with chat_id NULL, are removed here; their directories go at the
-- server's next retention sweep.

ALTER TABLE runs DROP CONSTRAINT runs_chat_id_fkey,
  ADD CONSTRAINT runs_chat_id_fkey FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE;
ALTER TABLE runs DROP CONSTRAINT runs_replay_of_fkey,
  ADD CONSTRAINT runs_replay_of_fkey FOREIGN KEY (replay_of) REFERENCES runs(id) ON DELETE CASCADE;

DELETE FROM runs WHERE chat_id IS NULL AND (kind <> 'replay' OR replay_of IS NULL);
