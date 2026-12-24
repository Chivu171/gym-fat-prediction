<#
.SYNOPSIS
    Helper runner for gym-fat-prediction tasks on Windows PowerShell.

.EXAMPLE
    .\run.ps1 all
    .\run.ps1 train
    .\run.ps1 train -Fast -OutDir $env:TEMP\gym_fast
    .\run.ps1 extend
    .\run.ps1 verify
    .\run.ps1 test
    .\run.ps1 app
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("train", "extend", "verify", "test", "app", "all")]
    [string]$Task = "all",

    [switch]$Fast,
    [int]$Sample = 0,
    [string]$OutDir = "",
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $Python = $VenvPython
} else {
    $Python = "python"
}

function Invoke-Step {
    param(
        [string]$Label,
        [string[]]$PyArgs
    )
    Write-Host "==> $Label" -ForegroundColor Cyan
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Label' failed with exit code $LASTEXITCODE."
    }
}

$CommonArgs = @()
if ($Fast) { $CommonArgs += "--fast" }
if ($Sample -gt 0) { $CommonArgs += @("--sample", "$Sample") }
if ($OutDir -ne "") { $CommonArgs += @("--out-dir", $OutDir) }

switch ($Task) {
    "train" {
        if ($Fast -and $OutDir -eq "") {
            Write-Warning "Using -Fast without -OutDir will overwrite main models/ and reports/."
        }
        Invoke-Step "Train models" (@("-m", "src.train") + $CommonArgs)
    }
    "extend" {
        Invoke-Step "Run extensions" (@("-m", "src.extend") + $CommonArgs)
    }
    "verify" {
        $VerifyArgs = @("-m", "src.verify")
        if ($OutDir -ne "") { $VerifyArgs += @("--out-dir", $OutDir) }
        Invoke-Step "Verify report numbers" $VerifyArgs
    }
    "test" {
        Invoke-Step "Run pytest" @("-m", "pytest", "-q")
    }
    "app" {
        if ($OutDir -ne "") {
            $env:GYM_MODELS_DIR = Join-Path $OutDir "models"
        }
        Invoke-Step "Launch Streamlit app" @("-m", "streamlit", "run", "app.py", "--server.port", "$Port")
    }
    "all" {
        if ($Fast -and $OutDir -eq "") {
            Write-Warning "Using -Fast without -OutDir will overwrite main models/ and reports/."
        }
        Invoke-Step "Train models" (@("-m", "src.train") + $CommonArgs)
        Invoke-Step "Run extensions" (@("-m", "src.extend") + $CommonArgs)
        $VerifyArgs = @("-m", "src.verify")
        if ($OutDir -ne "") { $VerifyArgs += @("--out-dir", $OutDir) }
        Invoke-Step "Verify report numbers" $VerifyArgs
        Invoke-Step "Run pytest" @("-m", "pytest", "-q")
    }
}
