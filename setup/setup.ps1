# Pelican setup: gets everything ready to play your own copy of the game on this PC.
#
#  1. Builds larp.exe from this source if it is not here yet (only for a source checkout; the release zip has it).
#  2. Asks for your game: the game_scarlett_master.exe from your own Xbox dump.
#  3. Picks Series S or Series X settings from your graphics card's memory.
#  4. Gets Microsoft's Direct3D 12 runtime (from nuget.org), SDL3 for PlayStation pads (from the SDL project's
#     GitHub) and, on an NVIDIA card, DLSS (from NVIDIA's GitHub). None is shipped here; each comes straight from
#     its maker, under its maker's licence.
#  5. Writes Play.cmd and puts a "Pelican" shortcut on your desktop.
#
# Run it again any time to change the game or the settings. It never touches your game files or saves.
param(
    [string]$Game = '',
    [ValidateSet('', 'series-s', 'series-x')][string]$Console = '',
    [switch]$NoDlss,
    [switch]$NoShortcut,
    [switch]$Quiet
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$bin = Join-Path $root 'bin'
$ini = Join-Path $root 'pelican.ini'

function Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function Step([string]$Text) { Write-Host ''; Write-Host "== $Text" -ForegroundColor Cyan }
function Ask([string]$Question, [bool]$Default = $true) {
    if ($Quiet) { return $Default }
    $hint = if ($Default) { '[Y/n]' } else { '[y/N]' }
    $a = Read-Host "$Question $hint"
    if ([string]::IsNullOrWhiteSpace($a)) { return $Default }
    return $a.Trim().ToLower().StartsWith('y')
}

Say ''
Say '  PELICAN SETUP' 'Yellow'
Say '  Plays your own copy of the game on Windows, with the F4 mod menu.' 'Yellow'
Say '  No game files come with Pelican: you need your own dump of the game.' 'DarkYellow'

if (-not [Environment]::Is64BitOperatingSystem) { throw 'Pelican needs 64-bit Windows.' }
$build = [Environment]::OSVersion.Version.Build
if ($build -lt 19041) { throw "Pelican needs Windows 10 2004 or newer (this is build $build)." }

# Settings from an earlier run.
$saved = @{}
if (Test-Path $ini) {
    foreach ($line in Get-Content $ini) {
        if ($line -match '^\s*([a-z_]+)\s*=\s*(.*?)\s*$') { $saved[$Matches[1]] = $Matches[2] }
    }
}

# 1. larp.exe and its replacement shaders.
Step 'Pelican program'
$exe = Join-Path $bin 'larp.exe'
$shaders = Join-Path $bin 'shader-replace'
if ((Test-Path $exe) -and (Test-Path $shaders)) {
    Say "  ready: $exe" 'Green'
} elseif (Test-Path (Join-Path $root 'Cargo.toml')) {
    Say '  This is the source code, so larp.exe has to be built first (about 3-10 minutes).'
    Say '  Easier: download the ready-made zip from the Releases page instead.'
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw 'Rust is not installed. Install it from https://rustup.rs (with the Visual Studio C++ build tools), or use the Releases zip.'
    }
    if (-not (Ask '  Build it now?')) { throw 'Nothing was built.' }
    Push-Location $root
    try {
        & cargo build --release -p larp
        if ($LASTEXITCODE -ne 0) { throw 'The build failed (see above).' }
    } finally { Pop-Location }
    New-Item -ItemType Directory -Force $bin | Out-Null
    Copy-Item (Join-Path $root 'target\release\larp.exe') $exe -Force
    if (Test-Path $shaders) { Remove-Item $shaders -Recurse -Force }
    Copy-Item (Join-Path $root 'target\shader-replace') $shaders -Recurse -Force
    Say "  built: $exe" 'Green'
} else {
    throw "bin\larp.exe is missing. Download the Pelican zip from the Releases page again and unzip all of it."
}

# 2. The game.
Step 'Your game'
if (-not $Game -and $saved['game'] -and (Test-Path $saved['game'])) {
    Say "  last time: $($saved['game'])"
    if (Ask '  Keep using it?') { $Game = $saved['game'] }
}
if (-not $Game) {
    Say '  Pick game_scarlett_master.exe from your own Xbox dump of the game (a window is opening).'
    Add-Type -AssemblyName System.Windows.Forms
    $pick = New-Object System.Windows.Forms.OpenFileDialog
    $pick.Title = 'Pick your game: game_scarlett_master.exe (from your own dump)'
    $pick.Filter = 'The game (game_scarlett_master.exe)|game_scarlett_master.exe|Any program (*.exe)|*.exe'
    if ($pick.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { throw 'No game was picked.' }
    $Game = $pick.FileName
}
if (-not (Test-Path $Game -PathType Leaf)) { throw "Not found: $Game" }
$head = [IO.File]::ReadAllBytes($Game)[0..1]
if ($head[0] -ne 0x4D -or $head[1] -ne 0x5A) { throw "$Game is not a program file." }
if ($Game.Contains('%')) { throw "The game's path has a % in it, which the launcher cannot handle; move the dump to another folder." }
Say "  game: $Game" 'Green'

# 3. Series S or Series X, from the graphics card.
Step 'Graphics card'
$cards = @()
$class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
foreach ($k in Get-ChildItem $class -ErrorAction SilentlyContinue) {
    $p = Get-ItemProperty $k.PSPath -ErrorAction SilentlyContinue
    if (-not $p -or -not $p.DriverDesc) { continue }
    $mem = 0
    if ($p.'HardwareInformation.qwMemorySize') { $mem = [long]$p.'HardwareInformation.qwMemorySize' }
    elseif ($p.'HardwareInformation.MemorySize') { $mem = [long]([BitConverter]::ToUInt32([byte[]]$p.'HardwareInformation.MemorySize', 0)) }
    $cards += [pscustomobject]@{ Name = $p.DriverDesc; MB = [int]($mem / 1MB) }
}
$card = $cards | Sort-Object MB -Descending | Select-Object -First 1
if ($card) { Say "  $($card.Name), $([math]::Round($card.MB / 1024, 1)) GB" } else { Say '  (could not read the card)' }
$nvidia = [bool]($card -and $card.Name -match 'NVIDIA')
if (-not $Console) {
    $Console = if ($card -and $card.MB -ge 15000) { 'series-x' } else { 'series-s' }
    if ($saved['console'] -and -not $Quiet) {
        $Console = $saved['console']
    }
    Say "  settings: $Console (Series X needs about 16 GB of graphics memory; Series S is for 6-12 GB cards)"
    if (-not $Quiet -and -not (Ask "  Use $Console`?")) {
        $Console = if ($Console -eq 'series-s') { 'series-x' } else { 'series-s' }
        Say "  settings: $Console"
    }
}

# 4. Direct3D 12 runtime and DLSS, from their makers.
Step "Microsoft's Direct3D 12 runtime"
& (Join-Path $PSScriptRoot 'get-d3d12.ps1') -To (Join-Path $bin 'D3D12')

Step 'Controllers (PlayStation pads)'
try {
    & (Join-Path $PSScriptRoot 'get-sdl3.ps1') -To $bin
} catch {
    Say "  SDL3 was not set up ($($_.Exception.Message)). Xbox-style pads still work; PlayStation pads need Steam Input or DS4Windows." 'DarkYellow'
}

$dlss = Join-Path $bin 'dlss'
if ($nvidia -and -not $NoDlss) {
    Step 'NVIDIA DLSS'
    if ((Test-Path (Join-Path $dlss 'nvngx_dlss.dll'))) {
        Say "  already here: $dlss" 'Green'
    } elseif (Ask '  Get DLSS and DLSS frame generation from NVIDIA (about 70 MB)?') {
        $tmp = Join-Path $root 'cache\nvidia-sdk'
        try {
            & (Join-Path $PSScriptRoot 'get-nvidia-sdks.ps1') -To $tmp
            New-Item -ItemType Directory -Force $dlss | Out-Null
            $x64 = Join-Path $tmp 'Streamline\bin\x64'
            Get-ChildItem $x64 -File | Where-Object { $_.Name -in 'nvngx_dlss.dll', 'nvngx_dlssg.dll' -or $_.Name -match 'license.*\.txt$' } |
                Copy-Item -Destination $dlss -Force
            Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
            Say "  DLSS: $dlss" 'Green'
        } catch {
            Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
            Say "  DLSS was not set up ($($_.Exception.Message)). The game still runs, with its own upscaling." 'DarkYellow'
        }
    }
}

# 5. Folders, Play.cmd and the shortcut.
Step 'Launcher'
New-Item -ItemType Directory -Force (Join-Path $root 'cache'), (Join-Path $root 'data') | Out-Null
@"
game = $Game
console = $Console
"@ | Set-Content -Encoding ASCII $ini

$play = Join-Path $root 'Play.cmd'
@"
@echo off
rem Made by Pelican setup (setup\setup.ps1). Run Setup.cmd again to change the game or the settings.
cd /d "%~dp0"
if exist "%~dp0last-run.log" copy /y "%~dp0last-run.log" "%~dp0prev-run.log" >nul
set "LARP_CACHE_DIR=%~dp0cache"
set "LARP_DATA_DIR=%~dp0data"
set "LARP_DLSS_PATH=%~dp0bin\dlss"
set "LARP_SHADER_REPLACE=%~dp0bin\shader-replace"
set "LARP_PRELOAD_THREADS=max"
set "LARP_PIPELINE_HOLD_PRIORITY=normal"
echo Starting the game. The first start builds its shaders and can take a while; later starts are quicker.
echo In game: F4 opens the Pelican mod menu. The log is last-run.log in this folder.
"%~dp0bin\larp.exe" run "$Game" --execute --console $Console > "%~dp0last-run.log" 2>&1
echo.
echo The game closed (code %errorlevel%). If it crashed, last-run.log in this folder says why.
pause
"@ | Set-Content -Encoding ASCII $play
Say "  $play" 'Green'

if (-not $NoShortcut) {
    try {
        $desk = [Environment]::GetFolderPath('Desktop')
        $sh = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desk 'Pelican.lnk'))
        $sh.TargetPath = $play
        $sh.WorkingDirectory = $root
        $sh.IconLocation = "$exe,0"
        $sh.Description = 'Play with Pelican'
        $sh.Save()
        Say '  desktop shortcut: Pelican' 'Green'
    } catch { Say "  (no desktop shortcut: $($_.Exception.Message))" 'DarkYellow' }
}

Say ''
Say '  All set. Start the game with the Pelican shortcut or Play.cmd.' 'Green'
Say '  In game, F4 opens the mod menu (or RB + d-pad left on a pad; arrows or d-pad to move, Enter or A/Cross to pick).' 'Green'
if (-not $Quiet -and (Ask '  Start the game now?' $false)) { Start-Process $play -WorkingDirectory $root }
