param(
    [switch]$InstallDeps,
    [switch]$NoBrowser,
    [int]$Port = 8000,
    [int]$HealthTimeoutSec = 60
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $repoRoot

$usePyLauncher = $false
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonName = "py"
    $usePyLauncher = $true
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonName = "python"
} else {
    throw "Python is not available in PATH (python/py)."
}

if ($usePyLauncher) {
    Write-Host "Using Python launcher: py -3" -ForegroundColor DarkGray
} else {
    Write-Host "Using Python executable: python" -ForegroundColor DarkGray
}

function Invoke-Python {
    param([string[]]$Args)
    if ($usePyLauncher) {
        & $pythonName -3 @Args
    } else {
        & $pythonName @Args
    }
}

function Test-UrlHealthy {
    param([string]$Url)
    try {
        $resp = Invoke-RestMethod -Uri $Url -TimeoutSec 3
        if ($resp -and $resp.status -eq "healthy") {
            return $true
        }
        return $false
    } catch {
        return $false
    }
}

function Find-UsablePort {
    param([int]$StartPort)
    $port = $StartPort
    for ($i = 0; $i -lt 20; $i++) {
        $busy = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        if (-not $busy) { return $port }
        $port++
    }
    throw "No free port found from $StartPort to $($StartPort + 19)."
}

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item -Path ".env.example" -Destination ".env"
    Write-Host "Created .env from .env.example" -ForegroundColor Yellow
}

if ($InstallDeps) {
    Write-Host "Installing Python dependencies..." -ForegroundColor Cyan
    Invoke-Python -Args @("-m", "pip", "install", "-r", "requirements.txt")
}

$targetPort = $Port
$healthUrl = "http://127.0.0.1:$targetPort/health"
$uiUrl = "http://localhost:$targetPort"

$existing = Get-NetTCPConnection -LocalPort $targetPort -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    if (Test-UrlHealthy -Url $healthUrl) {
        Write-Host "memo-main is already running on $uiUrl" -ForegroundColor Yellow
        if (-not $NoBrowser) {
            Start-Process $uiUrl
            Start-Process "$uiUrl/admin"
        }
        exit 0
    }

    $newPort = Find-UsablePort -StartPort ($targetPort + 1)
    Write-Host "Port $targetPort is occupied by another process, switching to $newPort." -ForegroundColor Yellow
    $targetPort = $newPort
    $uiUrl = "http://localhost:$targetPort"
}

Write-Host "Starting memo-main on $uiUrl" -ForegroundColor Green
if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($HealthUrl, $UiUrl, $TimeoutSec)
        $deadline = (Get-Date).AddSeconds($TimeoutSec)
        while ((Get-Date) -lt $deadline) {
            try {
                $resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
                if ($resp -and $resp.status -eq "healthy") {
                    Start-Process $UiUrl
                    Start-Process "$UiUrl/admin"
                    return
                }
            } catch {}
            Start-Sleep -Milliseconds 700
        }
        Write-Warning "Health check timed out. Open manually: $UiUrl and $UiUrl/admin"
    } -ArgumentList $healthUrl, $uiUrl, $HealthTimeoutSec | Out-Null
}

Invoke-Python -Args @("-m", "uvicorn", "web_app_multimodal:app", "--host", "0.0.0.0", "--port", "$targetPort")
