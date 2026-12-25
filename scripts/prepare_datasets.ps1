$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
Write-Error 'No authorized single-class Indian image labels or reviewed instance masks are available. Preparation requires a licensed dataset and group IDs; Nutrition5k plate dish IDs are NOT dish class labels.' -ErrorAction Continue
exit 2
