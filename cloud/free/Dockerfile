# The whole server in one small container, without workers: people run their experiments on their own Google Colab. It
# fits the free plan of Render; the database is at Neon and the files are at Backblaze B2. See README.md.
#   docker build -f cloud/free/Dockerfile -t propagon-free .
FROM python:3.12-slim AS catalog
WORKDIR /srv
COPY pyproject.toml README.md LICENSE ./
COPY propagon ./propagon
RUN pip install --no-cache-dir .
COPY desktop/propagon_desktop ./desktop/propagon_desktop
COPY bot/propagon_bot ./bot/propagon_bot
COPY cloud/worker/propagon_worker ./worker/propagon_worker
RUN PYTHONPATH=worker:desktop:bot python -c "import json; from propagon_worker.catalog import catalog; json.dump(catalog(), open('/catalog.json', 'w'), allow_nan=False)"

FROM node:24-slim AS build
WORKDIR /srv
COPY cloud/api/package.json cloud/api/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY cloud/api/tsconfig.json cloud/api/tsconfig.build.json cloud/api/nest-cli.json ./
COPY cloud/api/src ./src
RUN npm run build && npm prune --omit=dev

# nginx with Node.js next to it
FROM nginx:1.28
COPY --from=build /usr/local/bin/node /usr/local/bin/
COPY --from=build /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /usr/lib/x86_64-linux-gnu/libgcc_s.so.1 /usr/lib/x86_64-linux-gnu/
RUN node --version && mkdir -p /etc/nginx/sites && touch /etc/nginx/sites/workers.inc
ENV NODE_ENV=production PORT=10000 CATALOG_FILE=/srv/catalog.json MACHINES_FILE=/srv/machines.json STORAGE=s3 TRUST_PROXIES=1 NODE_OPTIONS=--max-old-space-size=300
WORKDIR /srv
COPY --from=build /srv/node_modules ./node_modules
COPY --from=build /srv/dist ./dist
COPY --from=catalog /catalog.json ./
COPY cloud/api/package.json cloud/free/machines.json ./
COPY cloud/api/migrations ./migrations
COPY cloud/nginx/site.inc /etc/nginx/site.inc
COPY cloud/free/nginx.conf /etc/nginx/free.conf
COPY cloud/free/start.sh /start.sh
COPY cloud/web /srv/web
COPY desktop/propagon_desktop/ui/charts.js desktop/propagon_desktop/ui/map.js /srv/web/
COPY desktop/propagon_desktop/ui/fonts /srv/web/fonts
USER nginx
CMD ["sh", "/start.sh"]
