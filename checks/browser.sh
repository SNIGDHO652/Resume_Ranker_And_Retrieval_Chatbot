#!/bin/bash
set -eu
export WRANGLER_SEND_METRICS=false WRANGLER_HIDE_BANNER=true
export TEST_MAIL="$(mktemp)"
export TEST_EDGE="$(python -c 'import secrets;print(secrets.token_hex(32))')"
python -m checks.browser_server &
api=$!
cd web
node_modules/.bin/wrangler dev --local --ip 127.0.0.1 --port 8787 --var "PYTHON_ORIGIN:http://127.0.0.1:8000" --var "EDGE_SECRET:$TEST_EDGE" &
worker=$!
trap 'kill "$api" "$worker" || true; rm -f "$TEST_MAIL"' EXIT
for i in {1..50};do
  if curl -sf http://localhost:8787/api/profile;then break;fi
  sleep 0.5
done
npm run test:browser
