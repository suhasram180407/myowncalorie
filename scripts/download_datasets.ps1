param(
    [ValidateSet('plan', 'acquire', 'report')]
    [string]$Action = 'plan'
)
$ErrorActionPreference = 'Stop'
$tool = Join-Path $PSScriptRoot '..\data_pipeline\download\acquire.py'
python -I $tool $Action
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
