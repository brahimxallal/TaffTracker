# One-command setup for Windows: .\setup.ps1 [--cpu] [--dry-run] [--yes]
# Finds 64-bit Python 3.12, then runs scripts\setup.py, which does the real work.
# If PowerShell blocks scripts on this PC, run setup.bat instead. It starts this
# file for this one run without changing the execution policy.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# No double quotes inside: Windows PowerShell 5.1 does not escape them for native programs.
$check = 'import struct,sys;sys.exit(not(sys.version_info[:2]==(3,12) and struct.calcsize(''P'')==8))'

function Test-Python([string]$Exe, [string[]]$Prefix) {
    $ErrorActionPreference = 'Continue'
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $false }
    try {
        & $Exe @Prefix -c $check 2>&1 | Out-Null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$tries = @(
    @{ Exe = $env:TAFF_SETUP_PYTHON; Prefix = @() },
    @{ Exe = 'py'; Prefix = @('-3.12') },
    @{ Exe = 'python'; Prefix = @() },
    @{ Exe = 'python3'; Prefix = @() },
    @{ Exe = (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'); Prefix = @() }
)
$found = $null
foreach ($try in $tries) {
    if (-not $try.Exe) { continue }
    if (Test-Python $try.Exe $try.Prefix) {
        $found = $try
        break
    }
}

if (-not $found) {
    Write-Host 'Python 3.12 (64-bit) was not found. Install it with: winget install -e --id Python.Python.3.12'
    Write-Host 'Then open a new terminal and run .\setup.ps1 again.'
    exit 1
}

$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$prefix = $found.Prefix
& $found.Exe @prefix -X utf8 -m scripts.setup @args
exit $LASTEXITCODE
