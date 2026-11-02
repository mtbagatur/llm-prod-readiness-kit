#!/usr/bin/env bash
# Usage: scripts/ask.sh "How do I transfer ownership?"
set -euo pipefail
q=${1:-"When are failed card payments retried?"}
curl -s localhost:8080/ask -H 'content-type: application/json' \
  -d "$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1]}))' "$q")" | python3 -m json.tool
