$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3.11 -m venv .venv; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
& .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Push-Location frontend
try { npm ci; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } finally { Pop-Location }
Write-Host 'Installed local development dependencies. Configure JWT_SECRET and DATABASE_URL before production startup.'
