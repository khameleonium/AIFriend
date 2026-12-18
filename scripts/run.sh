#!/usr/bin/env bash
# Thin Linux/macOS launcher for AIFriend v2 (Voice Lab + Live HUD + Speech Server)
set -euo pipefail
cd "$(dirname "$0")/.."
uv run aifriend run --open-ui
