#!/bin/sh
# nginx in front and the server behind it. When one of them ends, the container ends, and Render starts it again.
set -eu
sed "s/@PORT@/$PORT/" /etc/nginx/free.conf > /tmp/nginx.conf
PORT=3000 node dist/main.js & node=$!
nginx -c /tmp/nginx.conf & web=$!
trap 'kill -TERM $node $web 2>/dev/null; wait' TERM INT
while kill -0 $node 2>/dev/null && kill -0 $web 2>/dev/null; do sleep 2 & wait $! || true; done
kill -TERM $node $web 2>/dev/null || true
exit 1
