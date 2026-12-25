param(
    [string]$RunId,
    [string]$DataRoot,
    [string]$Config,
    [string]$Output
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$registry = Join-Path $root 'models/registry'
if (!(Test-Path $python)) { throw 'Python 3.11 virtual environment missing at .venv' }
if (!$Config) { $Config = Join-Path $root 'configs/inference.yaml' }
if (!$RunId) {
    $index = Join-Path $registry 'registry.json'
    if (!(Test-Path $index)) { throw 'No trained models in registry; run train_models.ps1 first' }
    $entries = Get-Content $index -Raw | ConvertFrom-Json
    if (!$entries.runs -or $entries.runs.Count -eq 0) { throw 'No completed training runs' }
    $RunId = $entries.runs[-1].run_id
}
if ($RunId -notmatch '^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$') { throw 'Invalid run id' }
$manifest = Join-Path $registry "runs/$RunId/manifest.json"
if (!$Output) { $Output = Join-Path $registry "runs/$RunId/evaluation.json" }
$arguments = @('-I', (Join-Path $root 'ml/evaluate.py'), '--manifest', $manifest,
               '--config', $Config, '--output', $Output)
if ($DataRoot) { $arguments += @('--data-root', $DataRoot) }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed with exit code $LASTEXITCODE" }
