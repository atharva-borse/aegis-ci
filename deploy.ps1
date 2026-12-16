<#
.SYNOPSIS
Packages c:\ci-healer with tar.exe, uploads via scp, and deploys to OCI via docker compose.
#>
param(
    [string]$ServerIp = "",
    [string]$User = "ubuntu",
    [string]$KeyPath = "$HOME\.ssh\oracle.key",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

# Set your Oracle VM Public IP below if you prefer running .\deploy.ps1 with no arguments:
$ConfiguredServerIp = ""

if ([string]::IsNullOrWhiteSpace($ServerIp)) {
    if (-not [string]::IsNullOrWhiteSpace($ConfiguredServerIp)) {
        $ServerIp = $ConfiguredServerIp
    } elseif (-not [string]::IsNullOrWhiteSpace($env:OCI_HOST)) {
        $ServerIp = $env:OCI_HOST
    } else {
        $ServerIp = (Read-Host "Enter your Oracle VM Public IP").Trim()
    }
}

if ([string]::IsNullOrWhiteSpace($ServerIp)) {
    throw "Oracle VM Public IP is required. Pass -ServerIp <PUBLIC_IP> or set `$env:OCI_HOST."
}

if (-not (Test-Path $KeyPath)) {
    throw "SSH private key not found at '$KeyPath'. Save your OCI key there first."
}

$ProjectDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ProjectDir)) {
    $ProjectDir = (Get-Location).Path
}

if (-not (Test-Path (Join-Path $ProjectDir ".env"))) {
    Write-Warning "No .env file found in '$ProjectDir'. Make sure .env with GEMINI_API_KEY exists on the VM."
}

$ArchiveName = "aegis-deploy-$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()).tar.gz"
$ArchivePath = Join-Path $env:TEMP $ArchiveName
$RemoteArchive = "/tmp/$ArchiveName"
$SshOpts = @("-i", $KeyPath, "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15")

Push-Location $ProjectDir
try {
    Write-Host "==> [1/4] Packaging project from $ProjectDir..." -ForegroundColor Cyan
    & tar.exe `
        --exclude=".git" `
        --exclude="venv" `
        --exclude=".venv" `
        --exclude="__pycache__" `
        --exclude=".pytest_cache" `
        --exclude="node_modules" `
        --exclude="temp_runs" `
        --exclude="data" `
        --exclude="checkpoints.db*" `
        --exclude="fix_memory.db*" `
        --exclude="*.pyc" `
        --exclude="*.tar.gz" `
        -czf $ArchivePath .
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe failed with exit code $LASTEXITCODE"
    }

    $sizeKb = [Math]::Round((Get-Item $ArchivePath).Length / 1KB, 1)
    Write-Host "    Created $ArchivePath ($sizeKb KB)"

    Write-Host "==> [2/4] Uploading bundle via scp to ${User}@${ServerIp}..." -ForegroundColor Cyan
    & scp.exe @SshOpts $ArchivePath "${User}@${ServerIp}:${RemoteArchive}"
    if ($LASTEXITCODE -ne 0) {
        throw "scp.exe failed with exit code $LASTEXITCODE"
    }

    Write-Host "==> [3/4] Extracting & deploying via docker compose on Oracle VM..." -ForegroundColor Cyan
    $RemoteScript = "set -e; mkdir -p ~/app/data/users; tar -xzf $RemoteArchive -C ~/app; rm -f $RemoteArchive; cd ~/app; chown -R 1000:1000 ~/app/data 2>/dev/null || sudo chown -R 1000:1000 ~/app/data 2>/dev/null || true; if [ -f .env ]; then chmod 600 .env; fi; docker compose up -d --build --remove-orphans; docker image prune -f"
    & ssh.exe @SshOpts "${User}@${ServerIp}" $RemoteScript
    if ($LASTEXITCODE -ne 0) {
        throw "Remote deployment via ssh.exe failed with exit code $LASTEXITCODE"
    }

    Write-Host "==> [4/4] Verifying live health endpoint..." -ForegroundColor Cyan
    $AppUrl = "http://${ServerIp}:${Port}"
    $Healthy = $false
    for ($i = 1; $i -le 10; $i++) {
        try {
            $resp = Invoke-RestMethod -Uri "$AppUrl/api/health" -TimeoutSec 5
            if ($resp.status -eq "ok") {
                $Healthy = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 2
        }
    }

    if ($Healthy) {
        Write-Host ""
        Write-Host "Deployment succeeded and passed /api/health!" -ForegroundColor Green
        Write-Host "Live App URL: $AppUrl" -ForegroundColor Green
    } else {
        Write-Warning "Container started, but $AppUrl/api/health did not respond yet. Check OCI VCN Security List TCP/$Port and run: ssh -i `"$KeyPath`" ${User}@${ServerIp} `"cd ~/app && docker compose logs --tail 50`""
        Write-Host "App URL: $AppUrl"
    }
}
finally {
    Pop-Location
    if (Test-Path $ArchivePath) {
        Remove-Item $ArchivePath -Force -ErrorAction SilentlyContinue
    }
}
