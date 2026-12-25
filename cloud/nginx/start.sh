#!/bin/sh
# Writes the site for $DOMAIN, with a certificate of its own until the one of Let's Encrypt is there, and starts nginx.
set -eu
sites=/etc/nginx/sites tls=/etc/nginx/tls
mkdir -p $sites $tls
: > $sites/workers.inc
for a in ${WORKERS_FROM:-}; do echo "allow $a;" >> $sites/workers.inc; done

if [ "${DOMAIN:-localhost}" = localhost ]; then
    printf 'server {\n    listen 80 default_server;\n    include /etc/nginx/site.inc;\n}\n' > $sites/site.conf
    exec nginx -g 'daemon off;'
fi

cat > $sites/site.conf <<EOF
server {
    listen 80 default_server;
    location /.well-known/acme-challenge/ { root /var/www/acme; }
    location / { return 301 https://$DOMAIN\$request_uri; }
}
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
live=/etc/letsencrypt/live/$DOMAIN
take() { [ -f $live/fullchain.pem ] && ! cmp -s $live/fullchain.pem $tls/fullchain.pem && cp -L $live/fullchain.pem $live/privkey.pem $tls/; }
take || [ -f $tls/fullchain.pem ] || openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=$DOMAIN" -keyout $tls/privkey.pem -out $tls/fullchain.pem 2>/dev/null
chmod 600 $tls/privkey.pem
# certbot renews in its own container; a new certificate is taken within a minute
while sleep 30; do if take; then nginx -s reload && echo "new certificate for $DOMAIN"; fi; done &
exec nginx -g 'daemon off;'
