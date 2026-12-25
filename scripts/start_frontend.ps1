$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..\frontend')
try {
    if (-not (Test-Path node_modules)) { throw 'Run scripts/setup.ps1 first.' }
    npm run dev
    exit $LASTEXITCODE
} finally { Pop-Location }
