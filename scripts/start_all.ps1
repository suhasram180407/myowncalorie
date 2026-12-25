$ErrorActionPreference = 'Stop'
$backend = Start-Process powershell -ArgumentList @('-NoProfile', '-NoExit', '-File', (Join-Path $PSScriptRoot 'start_backend.ps1')) -PassThru
Write-Host "Backend started with PID $($backend.Id)."
& (Join-Path $PSScriptRoot 'start_frontend.ps1')
exit $LASTEXITCODE
