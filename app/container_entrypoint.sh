#!/usr/bin/env bash
set -euo pipefail

python3 /app/migrate_runtime.py
exec python3 /app/web_server.py
