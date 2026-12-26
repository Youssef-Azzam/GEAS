#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for py in .venv/bin/python python3 python3.13 python3.12 python3.11 python3.10 python; do
  if "$py" -c 'import sys; sys.exit(not (3,10)<=sys.version_info[:2]<=(3,13))' 2>/dev/null; then
    exec "$py" tools/setup_geas.py "$@"
  fi
done
echo "Install Python 3.10–3.13 with pip and venv." >&2
exit 1
