#!/usr/bin/env bash
# Thin Linux/macOS launcher for AIFriend v2 environment check
set -euo pipefail
cd "$(dirname "$0")/.."
uv run aifriend doctor
