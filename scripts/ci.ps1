param(
    [string[]] $Only = @(),
    [string[]] $Skip = @(),
    [switch] $DryRun,
    [switch] $Help,
    [Parameter(ValueFromRemainingArguments = $true)]
    [object[]] $RemainingArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$CheckOrder = @(
    "suppressions",
    "ruff-format",
    "ruff-check",
    "pyrefly",
    "pytest",
    "playwright",
    "macos-desktop"
)

function Show-Usage {
    @"
Usage: ci.ps1 [options]

Runs the local sequence for checks enforced by GitHub CI.
Requires uv on PATH when running Ruff, Pyrefly, pytest, or Playwright checks.
Local ruff checks repair formatting and autofixable lint before later checks.

Checks (in order):
  suppressions   Ban type ignores and legacy future annotations
  ruff-format    uv run ruff format
  ruff-check     uv run ruff check --fix
  pyrefly        uv run pyrefly check --error-stale-baseline
  pytest         uv run pytest -v --tb=short
  playwright     Install Chromium and run deterministic Admin browser tests
  macos-desktop  Build and test the native app (macOS GUI required, -Only)

Options:
  -Only ID              Run only the given check (repeatable)
  -Skip ID              Skip the given check (repeatable)
  -DryRun               Print commands without running them.
  -Help                 Show this help text.
"@
}

function Write-Step {
    param([string] $Message)

    Write-Host ""
    Write-Host "==> $Message"
}

function Format-Argument {
    param([string] $Value)

    if ($Value -match '^[A-Za-z0-9_./:@%+=,\[\]-]+$') {
        return $Value
    }

    return "'" + ($Value -replace "'", "''") + "'"
}

function Invoke-CiCommand {
    param(
        [string] $FilePath,
        [string[]] $Arguments = @()
    )

    $parts = @($FilePath) + $Arguments
    $commandText = ($parts | ForEach-Object { Format-Argument ([string] $_) }) -join " "
    Write-Host "+ $commandText"

    if (-not $DryRun) {
        & $FilePath @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code ${LASTEXITCODE}: $commandText"
        }
    }
}

function Test-ValidCheckId {
    param([string] $CheckId)

    return $CheckOrder -contains $CheckId
}

function Assert-ValidCheckId {
    param([string] $CheckId)

    if (-not (Test-ValidCheckId $CheckId)) {
        throw "unknown check id: $CheckId (expected one of: $($CheckOrder -join ', '))"
    }
}

function Test-ShouldRunCheck {
    param([string] $CheckId)

    if ($CheckId -eq "macos-desktop" -and $Only.Count -eq 0) {
        return $false
    }

    if ($Only.Count -gt 0 -and ($Only -notcontains $CheckId)) {
        return $false
    }

    if ($Skip -contains $CheckId) {
        return $false
    }

    return $true
}

function Assert-UvAvailable {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv is required but was not found on PATH. Install uv first (see README or scripts/install.ps1)."
    }
}

function Test-SelectedChecksNeedUv {
    if ($DryRun) {
        return $false
    }

    foreach ($checkId in $CheckOrder) {
        if ((Test-ShouldRunCheck $checkId) -and $checkId -ne "suppressions") {
            return $true
        }
    }

    return $false
}

function Invoke-SuppressionsCheck {
    Write-Step "Ban suppressions and legacy annotations"
    $pattern = '# type: ignore|# ty: ignore|#\s*pyrefly:\s*ignore|from __future__ import annotations'
    Write-Host "+ Get-ChildItem -Recurse -Include *.py,*.pyi (excluding .venv, .git) | Select-String '$pattern'"

    if (-not $DryRun) {
        $scanErrors = @()
        $matches = Get-ChildItem -Path . -Recurse -Include *.py,*.pyi -File -ErrorAction SilentlyContinue -ErrorVariable +scanErrors |
            Where-Object {
                $full = $_.FullName
                $full -notmatch '[\\/]\.venv[\\/]' -and
                    $full -notmatch '[\\/]\.git[\\/]'
            } |
            Select-String -Pattern $pattern -ErrorAction SilentlyContinue -ErrorVariable +scanErrors

        if ($scanErrors) {
            $scanErrors | ForEach-Object {
                Write-Warning "Suppression scan could not inspect a path: $_"
            }
        }

        if ($matches) {
            $matches | ForEach-Object { Write-Host $_.Line }
            throw "Type-checker suppressions and legacy future annotations are not allowed. Fix the underlying type/import issue instead."
        }
    }
}

function Invoke-RuffFormatCheck {
    Write-Step "ruff format"
    Invoke-CiCommand -FilePath "uv" -Arguments @("run", "ruff", "format")
}

function Invoke-RuffLintCheck {
    Write-Step "ruff check --fix"
    Invoke-CiCommand -FilePath "uv" -Arguments @("run", "ruff", "check", "--fix")
}

function Invoke-PyreflyCheck {
    Write-Step "pyrefly check"
    Invoke-CiCommand -FilePath "uv" -Arguments @("run", "pyrefly", "check", "--error-stale-baseline")
}

function Invoke-PytestCheck {
    Write-Step "pytest"
    Invoke-CiCommand -FilePath "uv" -Arguments @("run", "pytest", "-v", "--tb=short")
}

function Invoke-PlaywrightCheck {
    Write-Step "playwright"
    Invoke-CiCommand -FilePath "uv" -Arguments @("run", "playwright", "install", "chromium")
    Invoke-CiCommand -FilePath "uv" -Arguments @(
        "run", "pytest", "e2e", "-v", "--tb=short",
        "--tracing=retain-on-failure", "--screenshot=only-on-failure",
        "--full-page-screenshot", "--output=test-results"
    )
}

function Invoke-Check {
    param([string] $CheckId)

    switch ($CheckId) {
        "suppressions" { Invoke-SuppressionsCheck }
        "ruff-format" { Invoke-RuffFormatCheck }
        "ruff-check" { Invoke-RuffLintCheck }
        "pyrefly" { Invoke-PyreflyCheck }
        "pytest" { Invoke-PytestCheck }
        "playwright" { Invoke-PlaywrightCheck }
        "macos-desktop" {
            Write-Step "macOS desktop"
            Invoke-CiCommand -FilePath "uv" -Arguments @("run", "--locked", "python", "scripts/build_macos_launcher.py")
            Invoke-CiCommand -FilePath "uv" -Arguments @("run", "--locked", "pytest", "--confcutdir=smoke/desktop", "-n", "0", "-s", "-v", "smoke/desktop")
        }
        default { throw "unknown check id: $CheckId" }
    }
}

if ($Help) {
    Show-Usage
    return
}

if ($RemainingArgs.Count -gt 0) {
    Show-Usage
    throw "Unknown option: $($RemainingArgs -join ' ')"
}

foreach ($checkId in $Only) {
    Assert-ValidCheckId $checkId
}

foreach ($checkId in $Skip) {
    Assert-ValidCheckId $checkId
}

if (Test-SelectedChecksNeedUv) {
    Assert-UvAvailable
}

foreach ($checkId in $CheckOrder) {
    if (Test-ShouldRunCheck $checkId) {
        Invoke-Check $checkId
    }
}

Write-Host ""
Write-Host "All selected CI checks passed."
