#!/usr/bin/env bash
# Thin Linux/macOS launcher for AIFriend v2 Speech Server & Voice Lab
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --no-sync aifriend speech-server
