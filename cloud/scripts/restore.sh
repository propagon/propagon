#!/bin/sh
# Puts a backup back, in place of what is there now:  scripts/restore.sh backups/2026-01-31-030000
set -eu
from=$(cd "${1:?the folder of a backup}" && pwd)
cd "$(dirname "$0")/.."
[ -s "$from/database.dump" ] && [ -f "$from/files.tar" ] || { echo "$from is not a complete backup"; exit 1; }
printf 'Everything that is stored now is replaced by %s. Type yes: ' "$from"; read -r ok; [ "$ok" = yes ] || exit 1
docker compose up -d --wait db api
docker compose exec -T api tar -C /data -xf - < "$from/files.tar"
docker compose stop api worker
docker compose exec -T db pg_restore -U propagon -d propagon --clean --if-exists --single-transaction < "$from/database.dump"
docker compose up -d --wait
echo "Restored"
