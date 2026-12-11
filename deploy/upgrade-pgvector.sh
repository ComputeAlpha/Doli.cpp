#!/usr/bin/env bash
# Upgrades pgvector on the host's PostgreSQL 16 from Ubuntu's 0.6.0 to the
# PostgreSQL project's (PGDG) current release (0.8+), for iterative index
# scans: doli-server then keeps one HNSW index for all projects instead of
# one per project (M2.3 report, decision 1).
#
#   deploy/upgrade-pgvector.sh          run as yourself; it calls sudo
#
# Only pgvector comes from PGDG: an apt pin keeps every other package
# (postgresql-16, libpq, ...) on Ubuntu's versions. Other PostgreSQL
# servers on this machine (Docker containers) are not touched. The new
# library loads on the next connection; no PostgreSQL restart. Each
# database that has the extension is then updated with
# ALTER EXTENSION vector UPDATE (vectors and indexes are kept as they are).
set -euo pipefail

if [[ $EUID -eq 0 ]]; then
  echo "run this as yourself; it uses sudo where needed" >&2
  exit 1
fi
. /etc/os-release
CODENAME="${VERSION_CODENAME:?}"

sudo install -d /usr/share/postgresql-common/pgdg
sudo curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
  https://www.postgresql.org/media/keys/ACCC4CF8.asc
echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt ${CODENAME}-pgdg main" |
  sudo tee /etc/apt/sources.list.d/pgdg.list >/dev/null
# PGDG only for pgvector.
sudo tee /etc/apt/preferences.d/pgdg-pgvector-only >/dev/null <<'EOF'
Package: *
Pin: release o=apt.postgresql.org
Pin-Priority: 100

Package: postgresql-16-pgvector
Pin: release o=apt.postgresql.org
Pin-Priority: 600
EOF
sudo apt-get update
echo "--- what apt will change (nothing but postgresql-16-pgvector should be listed):"
apt-get -s install postgresql-16-pgvector | grep -E '^(Inst|Remv)' || true
read -r -p "Proceed? [y/N] " ok
[[ "$ok" == [yY] ]] || exit 1
sudo apt-get install -y postgresql-16-pgvector

for db in $(sudo -u postgres psql -Atc "SELECT datname FROM pg_database WHERE datallowconn"); do
  if [[ -n "$(sudo -u postgres psql -d "$db" -Atc "SELECT 1 FROM pg_extension WHERE extname = 'vector'")" ]]; then
    sudo -u postgres psql -d "$db" -qc 'ALTER EXTENSION vector UPDATE'
    echo "$db: vector $(sudo -u postgres psql -d "$db" -Atc "SELECT extversion FROM pg_extension WHERE extname = 'vector'")"
  fi
done
echo "Done. Restart doli-server: at start-up it builds the global index and drops the per-project ones."
