$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
if (-not (Test-Path .venv\Scripts\python.exe)) { throw 'Run scripts/setup.ps1 first.' }
& .venv\Scripts\python.exe scripts\diagnostics.py
exit $LASTEXITCODE
