#!/bin/sh
# Saves the database and the files of the users to backups/, and keeps the last 14. Every night with cron:
#   0 3 * * * /path/to/cloud/scripts/backup.sh
set -eu
cd "$(dirname "$0")/.."
umask 077
to=backups/$(date -u +%Y-%m-%d-%H%M%S)
mkdir -p "$to.part"
# the database first: a file that is stored meanwhile is extra, but none is missing
docker compose exec -T db pg_dump -U propagon -Fc propagon > "$to.part/database.dump"
docker compose exec -T api tar -C /data -cf - files > "$to.part/files.tar"
mv "$to.part" "$to"
ls -d backups/????-??-??-?????? | sort -r | tail -n +15 | while read -r old; do rm -r "$old"; done
du -sh "$to"
