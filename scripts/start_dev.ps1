[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$apiPort = 8000
$webPort = 5173
$api = "http://127.0.0.1:$apiPort"
$site = "http://127.0.0.1:$webPort"
$python = Join-Path $workspace '.venv/Scripts/python.exe'
$frontend = Join-Path $workspace 'frontend'

if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath (Join-Path $frontend 'node_modules/vite/bin/vite.js'))) {
    throw 'Install the project dependencies first. See README.md.'
}
$node = (Get-Command node -CommandType Application | Select-Object -First 1).Source

function Get-Runtime([string]$BaseUrl) {
    try { Invoke-RestMethod -Uri "$BaseUrl/api/runtime" -TimeoutSec 2 }
    catch { $null }
}

$portsInUse = Get-NetTCPConnection -State Listen -LocalPort $apiPort,$webPort -ErrorAction SilentlyContinue
if ($portsInUse) {
    $running = Get-Runtime $site
    if ($null -ne $running -and (Get-Runtime $api)) {
        Write-Host "$site is already running."
        return
    }
    throw "Port $apiPort or $webPort is already in use. Stop the existing listener and retry."
}

$logDir = Join-Path $workspace ('data/cache/dev-' + $webPort)
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$previousProxy = $env:HIT_DEV_API_URL
$backend = $null
$web = $null

try {
    $env:HIT_DEV_API_URL = $api
    $backend = Start-Process -FilePath $python -ArgumentList @('-m','uvicorn','backend.main:app','--host','127.0.0.1','--port',$apiPort) `
        -WorkingDirectory $workspace -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir 'backend.out.log') -RedirectStandardError (Join-Path $logDir 'backend.err.log')
    $web = Start-Process -FilePath $node -ArgumentList @('node_modules/vite/bin/vite.js','--port',$webPort) `
        -WorkingDirectory $frontend -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir 'frontend.out.log') -RedirectStandardError (Join-Path $logDir 'frontend.err.log')

    $deadline = [DateTime]::UtcNow.AddSeconds(35)
    do {
        $running = Get-Runtime $site
        if ($null -ne $running) {
            Write-Host "Open $site. Logs: $logDir"
            return
        }
        Start-Sleep -Milliseconds 250
    } while (!$backend.HasExited -and !$web.HasExited -and [DateTime]::UtcNow -lt $deadline)
    throw "Workbench did not become ready. See logs in $logDir"
} catch {
    if ($null -ne $web -and !$web.HasExited) { Stop-Process -Id $web.Id -ErrorAction SilentlyContinue }
    if ($null -ne $backend -and !$backend.HasExited) { Stop-Process -Id $backend.Id -ErrorAction SilentlyContinue }
    throw
} finally {
    $env:HIT_DEV_API_URL = $previousProxy
}
