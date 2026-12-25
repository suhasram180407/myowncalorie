param(
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [Parameter(Mandatory=$true)][string]$Metadata,
    [string]$Config,
    [switch]$ValidationOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
if (!(Test-Path $python)) { throw 'Python 3.11 virtual environment missing at .venv; create one with py -3.11 -m venv .venv' }
if (!$Config) { $Config = Join-Path $root 'configs/training.yaml' }
$arguments = @('-I', (Join-Path $root 'ml/train.py'), '--config', $Config,
               '--data-root', $DataRoot, '--metadata', $Metadata, '--registry', (Join-Path $root 'models/registry'))
if ($ValidationOnly) { $arguments += '--validation-only' }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
