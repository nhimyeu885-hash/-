param(
    [switch]$InstallDeps,
    [switch]$NoBrowser,
    [switch]$ForceLaunch
)

$ErrorActionPreference = "Stop"

function Ensure-EnvFile {
    param(
        [Parameter(Mandatory = $true)][string]$TargetPath,
        [Parameter(Mandatory = $true)][string]$TemplatePath
    )
    if (Test-Path $TargetPath) { return }
    if (-not (Test-Path $TemplatePath)) {
        Write-Warning "Template not found: $TemplatePath"
        return
    }
    Copy-Item -Path $TemplatePath -Destination $TargetPath -Force
    Write-Host "Created env file: $TargetPath" -ForegroundColor Yellow
}

function Read-EnvMap {
    param([Parameter(Mandatory = $true)][string]$EnvPath)
    $map = @{}
    if (-not (Test-Path $EnvPath)) { return $map }

    foreach ($line in Get-Content -Path $EnvPath) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        if ($line.TrimStart().StartsWith("#")) { continue }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) { continue }
        $key = $line.Substring(0, $idx).Trim()
        $value = $line.Substring($idx + 1).Trim()
        $map[$key] = $value
    }
    return $map
}

function Get-MissingEnvKeys {
    param(
        [Parameter(Mandatory = $true)][hashtable]$EnvMap,
        [Parameter(Mandatory = $true)][string[]]$RequiredKeys
    )
    $missing = @()
    foreach ($k in $RequiredKeys) {
        if (-not $EnvMap.ContainsKey($k)) {
            $missing += $k
            continue
        }
        $v = [string]$EnvMap[$k]
        if ([string]::IsNullOrWhiteSpace($v)) {
            $missing += $k
            continue
        }
        if ($v -match "^(?i)(your_|your-|xxx$|your$|changeme$|replace_me$)") {
            $missing += $k
            continue
        }
        if ($v -match "(?i)(your_[a-z0-9_]*_here|your-[a-z0-9-]*-here|your-project\.supabase\.co)") {
            $missing += $k
        }
    }
    return $missing
}

function Start-ServiceWindow {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][string]$WorkDir,
        [Parameter(Mandatory = $true)][string]$CommandText
    )

    $script = @"
`$Host.UI.RawUI.WindowTitle = '$Title'
Set-Location -LiteralPath '$WorkDir'
$CommandText
"@

    Start-Process -FilePath "powershell.exe" `
        -WorkingDirectory $WorkDir `
        -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $script) | Out-Null
}

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$memoRoot = $repoRoot
$dhServerDir = Join-Path $repoRoot "digital-human-v1\server"
$dhClientDir = Join-Path $repoRoot "digital-human-v1\client"

Write-Host "Repo root: $repoRoot"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python is not available in PATH."
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    throw "npm.cmd is not available in PATH."
}

Ensure-EnvFile -TargetPath (Join-Path $memoRoot ".env") -TemplatePath (Join-Path $memoRoot ".env.example")
Ensure-EnvFile -TargetPath (Join-Path $dhServerDir ".env") -TemplatePath (Join-Path $dhServerDir ".env.example")
Ensure-EnvFile -TargetPath (Join-Path $dhClientDir ".env") -TemplatePath (Join-Path $dhClientDir ".env.example")

$memoEnv = Read-EnvMap -EnvPath (Join-Path $memoRoot ".env")
$serverEnv = Read-EnvMap -EnvPath (Join-Path $dhServerDir ".env")
$clientEnv = Read-EnvMap -EnvPath (Join-Path $dhClientDir ".env")

$memoRequired = @(
    "SYSTEM_BASE_URL",
    "SYSTEM_API_KEY",
    "SYSTEM_MODEL",
    "USER_BASE_URL",
    "USER_API_KEY",
    "USER_MODEL"
)
$serverRequired = @(
    "OPENAI_API_KEY"
)
$clientRequired = @(
    "VITE_API_BASE_URL",
    "VITE_MEMO_API_BASE_URL"
)

$memoOptional = @(
    "SUPABASE_URL",
    "SUPABASE_SERVICE_ROLE_KEY"
)
$serverOptional = @(
    "ELEVENLABS_API_KEY",
    "ELEVENLABS_VOICE_ID"
)

$memoMissing = Get-MissingEnvKeys -EnvMap $memoEnv -RequiredKeys $memoRequired
$serverMissing = Get-MissingEnvKeys -EnvMap $serverEnv -RequiredKeys $serverRequired
$clientMissing = Get-MissingEnvKeys -EnvMap $clientEnv -RequiredKeys $clientRequired
$memoOptionalMissing = Get-MissingEnvKeys -EnvMap $memoEnv -RequiredKeys $memoOptional
$serverOptionalMissing = Get-MissingEnvKeys -EnvMap $serverEnv -RequiredKeys $serverOptional

$memoCanLaunch = $ForceLaunch -or ($memoMissing.Count -eq 0)
$serverCanLaunch = $ForceLaunch -or ($serverMissing.Count -eq 0)
$clientCanLaunch = $ForceLaunch -or ($clientMissing.Count -eq 0)

if (-not $memoCanLaunch) {
    Write-Warning ("Skip memo-main launch, missing .env keys: " + ($memoMissing -join ", "))
}
if (-not $serverCanLaunch) {
    Write-Warning ("Skip digital-human-v1/server launch, missing .env keys: " + ($serverMissing -join ", "))
}
if (-not $clientCanLaunch) {
    Write-Warning ("Skip digital-human-v1/client launch, missing .env keys: " + ($clientMissing -join ", "))
}
if ($memoOptionalMissing.Count -gt 0) {
    Write-Warning ("memo-main optional keys missing (memory features limited): " + ($memoOptionalMissing -join ", "))
}
if ($serverOptionalMissing.Count -gt 0) {
    Write-Warning ("digital-human-v1/server optional keys missing (TTS disabled): " + ($serverOptionalMissing -join ", "))
}

cmd /c "python -c ""import uvicorn,fastapi,supabase,langgraph"" >nul 2>nul"
$pythonDepsOk = ($LASTEXITCODE -eq 0)

$memoNeedsInstall = $InstallDeps -or (-not $pythonDepsOk)
$memoInstall = if ($memoNeedsInstall) { "python -m pip install -r requirements.txt`n" } else { "" }
$serverInstall = if ($InstallDeps -or -not (Test-Path (Join-Path $dhServerDir "node_modules"))) { "npm.cmd install`n" } else { "" }
$clientInstall = if ($InstallDeps -or -not (Test-Path (Join-Path $dhClientDir "node_modules"))) { "npm.cmd install`n" } else { "" }

$memoCommand = @"
Write-Host '[memo-main] Starting API on http://localhost:8000' -ForegroundColor Cyan
$memoInstall
python -m uvicorn web_app_multimodal:app --host 0.0.0.0 --port 8000
"@

$serverCommand = @"
Write-Host '[digital-human-v1/server] Starting on http://localhost:8787' -ForegroundColor Cyan
$serverInstall
npm.cmd run dev
"@

$clientCommand = @"
Write-Host '[digital-human-v1/client] Starting on http://localhost:5174' -ForegroundColor Cyan
$clientInstall
npm.cmd run dev
"@

if ($memoCanLaunch) {
    Start-ServiceWindow -Title "memo-main :8000" -WorkDir $memoRoot -CommandText $memoCommand
}
if ($serverCanLaunch) {
    Start-ServiceWindow -Title "digital-human-v1 server :8787" -WorkDir $dhServerDir -CommandText $serverCommand
}
if ($clientCanLaunch) {
    Start-ServiceWindow -Title "digital-human-v1 client :5174" -WorkDir $dhClientDir -CommandText $clientCommand
}

Write-Host ""
Write-Host "Launch summary:" -ForegroundColor Green
Write-Host "  - memo-main API    : " -NoNewline
Write-Host ($(if ($memoCanLaunch) { "started (http://localhost:8000)" } else { "skipped" }))
Write-Host "  - digital-human API: " -NoNewline
Write-Host ($(if ($serverCanLaunch) { "started (http://localhost:8787)" } else { "skipped" }))
Write-Host "  - digital-human UI : " -NoNewline
Write-Host ($(if ($clientCanLaunch) { "started (http://localhost:5174)" } else { "skipped" }))

if ((-not $NoBrowser) -and $clientCanLaunch) {
    Start-Sleep -Seconds 3
    Start-Process "http://localhost:5174"
}
