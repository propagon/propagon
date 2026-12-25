# Build from the repository: the charts, the map and the fonts are the ones of the desktop app.
#   docker build -f cloud/nginx/Dockerfile -t propagon-web .
FROM nginx:1.28-alpine
RUN apk add --no-cache openssl
COPY cloud/nginx/nginx.conf /etc/nginx/nginx.conf
COPY cloud/nginx/site.inc /etc/nginx/site.inc
COPY cloud/nginx/start.sh /start.sh
COPY cloud/web /srv/web
COPY desktop/propagon_desktop/ui/charts.js desktop/propagon_desktop/ui/map.js /srv/web/
COPY desktop/propagon_desktop/ui/fonts /srv/web/fonts
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s CMD wget -q -O /dev/null http://127.0.0.1:8080/ || exit 1
CMD ["sh", "/start.sh"]
