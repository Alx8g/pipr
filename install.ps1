# Install a verified pipr release binary on Windows x86_64.
# The script downloads the binary and SHA256SUMS.txt into a temporary directory,
# checks the exact release asset hash, and only then moves it into place.
[CmdletBinding()]
param(
    [string]$Version = $env:PIPR_VERSION,
    [string]$InstallDir = $env:PIPR_INSTALL_DIR,
    [string]$BaseUrl = $env:PIPR_RELEASE_BASE_URL
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-Failure([string]$Message, [int]$Code = 1) {
    [Console]::Error.WriteLine("install.ps1: $Message")
    exit $Code
}

if ($PSVersionTable.PSVersion.Major -lt 5) {
    Write-Failure 'PowerShell 5 or newer is required'
}

try {
    $osArchitecture = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
} catch {
    $osArchitecture = $env:PROCESSOR_ARCHITECTURE.ToLowerInvariant()
}
if ($osArchitecture -ne 'x64' -and $osArchitecture -ne 'amd64') {
    Write-Failure "unsupported operating system architecture: $osArchitecture"
}

$asset = 'pipr-windows-x86_64.exe'
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $localAppData = $env:LOCALAPPDATA
    if ([string]::IsNullOrWhiteSpace($localAppData)) {
        Write-Failure 'LOCALAPPDATA is not set; use -InstallDir or PIPR_INSTALL_DIR'
    }
    $InstallDir = Join-Path $localAppData 'pipr\bin'
}

$repo = 'https://github.com/Alx8g/pipr'
if (-not [string]::IsNullOrWhiteSpace($BaseUrl)) {
    $releaseBase = $BaseUrl.TrimEnd('/')
} elseif (-not [string]::IsNullOrWhiteSpace($Version)) {
    $cleanVersion = $Version.TrimStart('v')
    $releaseBase = "$repo/releases/download/v$cleanVersion"
} else {
    $releaseBase = "$repo/releases/latest/download"
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('pipr-install-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
$binaryTemp = Join-Path $tempRoot $asset
$sumsTemp = Join-Path $tempRoot 'SHA256SUMS.txt'
$staging = $null

try {
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -Uri "$releaseBase/$asset" -OutFile $binaryTemp -UseBasicParsing
    } catch {
        Write-Failure "could not download release asset $asset"
    }
    if (-not (Test-Path -LiteralPath $binaryTemp -PathType Leaf) -or (Get-Item -LiteralPath $binaryTemp).Length -eq 0) {
        Write-Failure 'downloaded release asset is missing or empty'
    }
    try {
        Invoke-WebRequest -Uri "$releaseBase/SHA256SUMS.txt" -OutFile $sumsTemp -UseBasicParsing
    } catch {
        Write-Failure 'could not download SHA256SUMS.txt'
    }
    if (-not (Test-Path -LiteralPath $sumsTemp -PathType Leaf) -or (Get-Item -LiteralPath $sumsTemp).Length -eq 0) {
        Write-Failure 'SHA256SUMS.txt is missing or empty'
    }

    $expected = $null
    $entryCount = 0
    $assetPattern = [regex]::Escape($asset)
    foreach ($line in [System.IO.File]::ReadLines($sumsTemp)) {
        if ($line -match "^([0-9a-f]{64})\s+$assetPattern\s*$") {
            $expected = $Matches[1]
            $entryCount += 1
        }
    }
    if ($entryCount -ne 1 -or [string]::IsNullOrWhiteSpace($expected)) {
        Write-Failure "SHA256SUMS.txt does not contain exactly one lowercase SHA-256 entry for $asset"
    }

    $actual = (Get-FileHash -LiteralPath $binaryTemp -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        Write-Failure "SHA-256 verification failed for $asset; installation stopped"
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $target = Join-Path $InstallDir 'pipr.exe'
    $staging = Join-Path $InstallDir ('.pipr-install-' + [Guid]::NewGuid().ToString('N') + '.tmp')
    Copy-Item -LiteralPath $binaryTemp -Destination $staging -Force
    Move-Item -LiteralPath $staging -Destination $target -Force
    $staging = $null

    Write-Output "pipr installed to $target"
    Write-Output "verified sha256 $actual"
} finally {
    if ($null -ne $staging -and (Test-Path -LiteralPath $staging)) {
        Remove-Item -LiteralPath $staging -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
