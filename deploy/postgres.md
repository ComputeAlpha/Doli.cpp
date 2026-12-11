# PostgreSQL for doli-server

doli-server keeps chats, documents, chunks, runs and settings in PostgreSQL 16
with pgvector (spec 7.7). It connects over the local Unix socket with peer
authentication, as the Unix user that runs it, so no password is stored
anywhere.

## One-time setup

```bash
sudo apt install postgresql-16 postgresql-16-pgvector
# A role for your user that may create databases (the `db` tests make
# throw-away ones), and the application database.
sudo -u postgres createuser --createdb "$USER"
sudo -u postgres createdb -O "$USER" doli
# pgvector in template1 (every new database, including test ones, gets it)
# and in doli. Creating the extension needs a superuser, hence postgres.
sudo -u postgres psql -d template1 -c 'CREATE EXTENSION IF NOT EXISTS vector'
sudo -u postgres psql -d doli      -c 'CREATE EXTENSION IF NOT EXISTS vector'
```

Check: `psql -d doli -Atc "select extversion from pg_extension where extname='vector'"` prints the version.

### pgvector 0.8 or later (recommended, M2.3)

Ubuntu 24.04 ships pgvector 0.6.0, which has no iterative index scans, so
doli-server keeps one partial HNSW index per project. With 0.8 or later it
keeps one index for all projects instead (it switches at start-up).
`deploy/upgrade-pgvector.sh` installs pgvector alone from the PostgreSQL
project's apt repository (an apt pin keeps everything else on Ubuntu's
packages) and updates the extension in every database that has it. Other
PostgreSQL servers on the machine, such as ones in Docker, are not affected.
On the build machine (2026-12-11) this gave pgvector 1.0.0. apt also took
the `postgresql-16` server packages from PGDG (same 16.16 release), which
pgvector's package depends on. If the script stops before its last step,
run `ALTER EXTENSION vector UPDATE` as `postgres` in every database that has
the extension, `template1` included.

## table_query sandbox (M2.2)

`table_query` (spec 7.5) runs model-written SQL over a project's tables as a
separate login role per project (`doli_tq_<db hash>_p<project>`) that can read
only that project's schema (`tq_p<project>`). The server creates these roles,
so its user needs CREATEROLE:

```bash
sudo -u postgres psql -c "ALTER ROLE \"$USER\" CREATEROLE"
```

The sandbox roles log in with a server-generated password over TCP to
`127.0.0.1` (Ubuntu's default `pg_hba.conf` allows `scram-sha-256` there; the
Unix socket's peer authentication would not accept them). Without
CREATEROLE the server logs that tables are unavailable, CSV upload answers
503, and the tool is not offered; nothing else changes. Roles and schemas of
deleted projects are dropped at start-up and on project deletion; the `db`
tests drop theirs before dropping their database.

## Schema

The server applies its migrations (`server/migrations/NNNN_*.sql`, compiled
into the binary) at start-up, each in one transaction, under an advisory
lock. `doli-server --migrate-only` applies them and exits. Applied versions
and checksums are in `schema_migrations`; the server refuses to start on a
database whose schema is newer than the build, or whose applied migration
text changed. Migrations are append-only: fix a mistake with a new file.

## Tests

The `db` tests (`ctest --preset db`) create `doli_test_<pid>_<n>` databases
through the `postgres` maintenance database and drop them afterwards
(`DROP DATABASE … WITH (FORCE)`). Override the admin connection with
`DOLI_TEST_PG`, e.g. `DOLI_TEST_PG='host=/var/run/postgresql dbname=postgres'`.
Without a reachable server the tests are skipped, not failed.

## Service

PostgreSQL runs under Ubuntu's own unit (`postgresql@16-main.service`);
`deploy/systemd/doli-server@.service` orders itself after it. Nothing
Doli-specific is changed in the PostgreSQL configuration yet; HNSW build
memory (`maintenance_work_mem`) is revisited with the indexes in M2.3.
