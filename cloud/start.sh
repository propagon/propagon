#!/bin/sh
# Starts everything, or updates it after a `git pull`. The first time it asks for the domain and writes .env.
set -eu
cd "$(dirname "$0")"
command -v docker >/dev/null || { echo "Docker is needed: https://docs.docker.com/engine/install/"; exit 1; }
if [ ! -f .env ]; then
    domain=${DOMAIN:-} email=${TLS_EMAIL:-}
    if [ -z "$domain" ] && [ -t 0 ]; then
        printf 'Domain that points to this server, for example cloud.example.com (empty: only this computer): '; read -r domain
        [ -z "$domain" ] || { printf 'Your email, for Let'"'"'s Encrypt: '; read -r email; }
    fi
    secret() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
    case "${domain:-localhost}" in
        localhost) url=http://localhost domain=localhost profile= ;;
        *[!A-Za-z0-9.-]*) echo "$domain is not a domain"; exit 1 ;;
        *) url=https://$domain profile=tls ;;
    esac
    umask 077
    sed -e "s|^DB_PASSWORD=.*|DB_PASSWORD=$(secret)|" -e "s|^WORKER_TOKEN=.*|WORKER_TOKEN=$(secret)|" -e "s|^PUBLIC_URL=.*|PUBLIC_URL=$url|" \
        -e "s|^DOMAIN=.*|DOMAIN=$domain|" -e "s|^COMPOSE_PROFILES=.*|COMPOSE_PROFILES=$profile|" -e "s|^TLS_EMAIL=.*|TLS_EMAIL=$email|" .env.example > .env
    echo "Settings are in $(pwd)/.env"
fi
docker compose up -d --build --wait
echo "Ready at $(sed -n 's/^PUBLIC_URL=//p' .env)"
echo "Invite the first person:  docker compose exec api npm run -s cli invite you@example.com"
