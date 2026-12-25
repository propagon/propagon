root /srv/web;
client_max_body_size 1m;
limit_conn conns 40;

add_header X-Content-Type-Options nosniff always;
add_header X-Frame-Options DENY always;
add_header Referrer-Policy same-origin always;
add_header Content-Security-Policy "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'" always;
add_header Cache-Control $caching always;

proxy_http_version 1.1;
proxy_set_header Connection "";
proxy_set_header Host $host;
# replaced, not added to: what a visitor writes there is not to be believed
proxy_set_header X-Forwarded-For $remote_addr;
proxy_set_header X-Forwarded-Proto $scheme;
proxy_read_timeout 300s;

location / { try_files $uri /index.html; }
location ~ ^/(?!api/).*\.[a-z0-9]+$ { try_files $uri =404; }

location /api/ {
    limit_req zone=calls burst=60 nodelay;
    client_max_body_size 4m;
    proxy_pass http://api;
}
location ^~ /api/auth/ {
    limit_req zone=signin burst=10 nodelay;
    proxy_pass http://api;
}
# files on their way in and archives on their way out are passed on as they come
location ~ ^/api/(maps$|runs/[0-9a-f-]+/files$|export$|(runs|experiments)/[0-9a-f-]+/download$) {
    limit_req zone=calls burst=60 nodelay;
    client_max_body_size 0;                      # the server counts, because the limit depends on the user
    client_body_timeout 120s;
    proxy_request_buffering off;
    proxy_max_temp_file_size 0;
    proxy_pass http://api;
}
# the computers of users, with their own tokens
location ^~ /api/mine/ {
    limit_req zone=calls burst=60 nodelay;
    client_max_body_size 0;
    proxy_request_buffering off;
    proxy_pass http://api;
}
# only for workers; `workers.inc` lists the addresses of those on other computers
location ^~ /api/internal/ {
    include /etc/nginx/sites/workers.inc;
    deny all;
    client_max_body_size 0;
    proxy_request_buffering off;
    proxy_pass http://api;
}
# the server checks who is asking, then lets nginx send the file from the disk (X-Accel-Redirect)
location ^~ /_files/ {
    internal;
    alias /data/files/;
}
