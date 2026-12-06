<#
  StrataFork: download and install the Qwen4-35B-A3B engine (shape q4_lite, component strata-q4-lite) by hand.

  Upstream Strata fetches this engine through its signed update feed when Qwen4 is chosen; StrataFork has no feed, so an
  installer without the engine fails with "could not read strata-feed.json". This script fetches upstream's published
  package from GitHub and puts it where Control looks:
      <install>\data\components\shapes\q4_lite\engine\<version>-<platform>-<backend>-<variant>\
  Control checks every file against the package's manifest (SHA-256) and its signature when the engine starts.

  Usage (StrataFork closed):
      powershell -ExecutionPolicy Bypass -File install-qwen4-engine.ps1
      powershell -ExecutionPolicy Bypass -File install-qwen4-engine.ps1 -InstallDir D:\software\Strata-fork -Variant cuda12
#>
param(
    [string]$InstallDir = 'C:\Strata-fork',
    [ValidateSet('auto', 'cuda13', 'cuda12')][string]$Variant = 'auto',
    [string]$Version = '0.1.75.1',
    [string]$Release = 'v0.2.28'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Say([string]$text) { Write-Host $text }
function Stop-With([string]$text) { Write-Host ''; Write-Host "错误：$text" -ForegroundColor Red; exit 1 }

# 1. the StrataFork folder
$InstallDir = $InstallDir.TrimEnd('\')
$data = Join-Path $InstallDir 'data'
if (-not (Test-Path (Join-Path $InstallDir 'StrataFork.exe')) -and -not (Test-Path $data)) {
    Stop-With "在 $InstallDir 找不到 StrataFork。请用 -InstallDir 指定安装目录，例如：-InstallDir D:\software\Strata-fork"
}
$components = Join-Path $data 'components'
$shapeRoot = Join-Path $components 'shapes\q4_lite\engine'

# 2. StrataFork must be closed (its engine or host may hold files open)
$running = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    try { $_.Path -and $_.Path.StartsWith($InstallDir, [System.StringComparison]::OrdinalIgnoreCase) } catch { $false }
}
if ($running) {
    Stop-With ("StrataFork 还在运行（" + (($running | Select-Object -ExpandProperty ProcessName -Unique) -join ', ') + "）。请先退出 StrataFork（包括托盘图标），再运行本脚本。")
}

# 3. which package: cuda13 needs driver 580.65+, cuda12 needs 576.02+
if ($Variant -eq 'auto') {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { $smi = Get-Item "$env:SystemRoot\System32\nvidia-smi.exe" -ErrorAction SilentlyContinue }
    if (-not $smi) { Stop-With '找不到 nvidia-smi，无法判断显卡驱动版本。请用 -Variant cuda13（驱动 580 及以上）或 -Variant cuda12 指定。' }
    $drv = (& $smi.Source --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
    if (-not $drv) { Stop-With 'nvidia-smi 没有返回驱动版本。请用 -Variant cuda13 或 -Variant cuda12 指定。' }
    $drvVer = [version]($drv.Trim())
    if ($drvVer -ge [version]'580.65') { $Variant = 'cuda13' }
    elseif ($drvVer -ge [version]'576.02') { $Variant = 'cuda12' }
    else { Stop-With "显卡驱动 $drvVer 太旧：Qwen4 引擎至少需要 576.02。请先更新 NVIDIA 驱动。" }
    Say "显卡驱动 $drvVer，使用 $Variant 版引擎。"
}

$asset = "strata-q4-lite-$Version-windows-x86_64-cuda-$Variant.tar.gz"
$url = "https://github.com/Niko1221/Strata/releases/download/$Release/$asset"
$work = Join-Path $env:TEMP ("strata-q4lite-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force $work | Out-Null
try {
    # 4. download (curl.exe ships with Windows 10 1803+ and shows progress; Invoke-WebRequest otherwise)
    $archive = Join-Path $work $asset
    Say "下载 $url"
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (Test-Path $curl) {
        & $curl -L --fail --retry 3 --connect-timeout 30 -o $archive $url
        if ($LASTEXITCODE -ne 0) { Stop-With "下载失败（curl 退出码 $LASTEXITCODE）。请检查网络，或用浏览器下载上面的地址。" }
    } else {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $archive -UseBasicParsing
    }
    $mb = [math]::Round((Get-Item $archive).Length / 1MB, 1)
    Say "已下载 $mb MB"

    # 5. unpack (tar.exe ships with Windows 10 1803+)
    $unpack = Join-Path $work 'unpack'
    New-Item -ItemType Directory -Force $unpack | Out-Null
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (-not (Test-Path $tar)) { Stop-With '这台电脑没有 tar.exe（需要 Windows 10 1803 或更新）。' }
    & $tar -xzf $archive -C $unpack
    if ($LASTEXITCODE -ne 0) { Stop-With "解压失败（tar 退出码 $LASTEXITCODE），下载的文件可能不完整，请重新运行。" }

    # 6. the package folder: the one that holds engine-component.json
    $manifestFile = Get-ChildItem $unpack -Recurse -Filter 'engine-component.json' | Select-Object -First 1
    if (-not $manifestFile) { Stop-With '压缩包里没有 engine-component.json，不是引擎包。' }
    $pkg = $manifestFile.Directory.FullName
    $m = Get-Content $manifestFile.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($m.id -ne 'strata-q4-lite' -or $m.shape -ne 'q4_lite') { Stop-With "这个包不是 Qwen4 引擎（id=$($m.id), shape=$($m.shape)）。" }
    if (-not (Test-Path (Join-Path $pkg 'strata.exe'))) { Stop-With '包里没有 strata.exe。' }
    $name = "$($m.version)-$($m.platform)-$($m.backend)" + $(if ($m.variant) { "-$($m.variant)" } else { '' })

    # 7. into place (an older copy of the same version is replaced)
    New-Item -ItemType Directory -Force $shapeRoot | Out-Null
    $dest = Join-Path $shapeRoot $name
    if (Test-Path $dest) {
        Say "替换已有的 $name"
        Remove-Item $dest -Recurse -Force
    }
    Move-Item $pkg $dest
    Say ''
    Say "已安装 Qwen4 引擎 $($m.version)（$($m.backend) $($m.variant)）到："
    Say "  $dest"
    Say ''
    Say '现在启动 StrataFork，重新安装 Qwen4 即可。'
}
finally {
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
}
