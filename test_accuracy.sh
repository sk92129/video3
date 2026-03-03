#!/usr/bin/env bash
set -euo pipefail

# Test the accuracy API endpoint.
curl -sS "http://localhost:8000/api/accuracy"
echo
