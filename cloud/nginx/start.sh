#!/bin/sh
# Writes the site for $DOMAIN and starts nginx. Until Let's Encrypt has given the first certificate, usually for less
# than a minute, visitors see that the server is being set up; no password can be typed without encryption.
set -eu
sites=/etc/nginx/sites tls=/etc/nginx/tls
mkdir -p $sites $tls
: > $sites/workers.inc
for a in ${WORKERS_FROM:-}; do echo "allow $a;" >> $sites/workers.inc; done

if [ "${DOMAIN:-localhost}" = localhost ]; then
    printf 'server {\n    listen 80 default_server;\n    include /etc/nginx/site.inc;\n}\n' > $sites/site.conf
    exec nginx -g 'daemon off;'
fi

http() {
    cat <<EOF
server {
    listen 80 default_server;
    location /.well-known/acme-challenge/ { root /var/www/acme; }
    location / { $1 }
}
EOF
}
https() {
    http "return 301 https://$DOMAIN\$request_uri;"
    cat <<EOF
server {
    listen 443 ssl default_server;
    http2 on;
    server_name $DOMAIN;
    ssl_certificate $tls/fullchain.pem;
    ssl_certificate_key $tls/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_session_cache shared:tls:10m;
    ssl_session_timeout 1d;
    ssl_session_tickets off;
    include /etc/nginx/site.inc;
    add_header Strict-Transport-Security "max-age=31536000" always;
}
EOF
}
live=/etc/letsencrypt/live/$DOMAIN
# a new certificate, the first or a renewed one
take() {
    [ -f "$live/fullchain.pem" ] && ! cmp -s "$live/fullchain.pem" $tls/fullchain.pem || return 1
    cp -L "$live/fullchain.pem" "$live/privkey.pem" $tls/ && chmod 600 $tls/privkey.pem && https > $sites/site.conf
}
take || http "default_type text/plain; return 503 'This server is being set up. Try again in a minute.\\n';" > $sites/site.conf
while sleep 15; do if take; then nginx -s reload && echo "new certificate for $DOMAIN"; fi; done &
exec nginx -g 'daemon off;'
