[CmdletBinding()]
param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.tmp\visual-gpu\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw "Missing CP5 environment: $python" }
    $options = @()
    if ($Smoke) { $options += '--smoke' }
    & $python -X utf8 -u -m yearproj.cp5.full @options
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
