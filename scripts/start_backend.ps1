$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
if (-not (Test-Path .venv\Scripts\python.exe)) { throw 'Run scripts/setup.ps1 first.' }
if (-not $env:JWT_SECRET) { Write-Warning 'Ephemeral development JWT secret: tokens expire on restart; set JWT_SECRET for persistent deployment.' }
& .venv\Scripts\python.exe -m alembic upgrade head
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
exit $LASTEXITCODE
