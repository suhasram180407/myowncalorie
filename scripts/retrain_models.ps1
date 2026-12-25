$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
Write-Error 'No promoted production classifier or reviewed, consented correction training set is available. Retraining is blocked until data and evaluation gates are satisfied; no candidate will be promoted automatically.' -ErrorAction Continue
exit 2
