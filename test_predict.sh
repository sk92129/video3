#!/usr/bin/env bash
set -euo pipefail

# Test the predict API endpoint.
curl -sS -X POST "http://localhost:8000/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"date":"2025-08-15"}'
echo
