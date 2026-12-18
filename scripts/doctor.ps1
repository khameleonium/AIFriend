# Thin Windows PowerShell launcher for AIFriend v2 environment check
Set-Location (Split-Path -Parent $PSScriptRoot)
uv run aifriend doctor
