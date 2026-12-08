# Fetches SDL3.dll (the SDL project's official Windows x64 build, about 1.3 MB, zlib licence) from the SDL
# project's GitHub releases into the given folder. With it the game sees PlayStation controllers (DualSense,
# DualShock 4) directly, with no Steam Input or DS4Windows; without it only Xbox-style (XInput) pads work.
# The zip is checked against the SHA-256 of the copy Pelican was tested with.
param(
    [string]$Version = '3.4.22',
    [Parameter(Mandatory)][string]$To
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$zipHash = '274A51D063F1E66DC4A529AF80E52E5F9DE382BE3F045B84F0560D76B277F417'
$url = "https://github.com/libsdl-org/SDL/releases/download/release-$Version/SDL3-$Version-win32-x64.zip"
$target = Join-Path $To 'SDL3.dll'
if (Test-Path $target) { Write-Host "  SDL3 is already in $To"; exit 0 }
New-Item -ItemType Directory -Force $To | Out-Null
$part = Join-Path $To "SDL3-$Version.zip.part"
try {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --output $part $url
        if ($LASTEXITCODE -ne 0) { throw "could not get $url" }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    }
    $hash = (Get-FileHash $part -Algorithm SHA256).Hash
    if ($hash -ne $zipHash) { throw "the SDL3 zip is not the one Pelican was tested with (SHA-256 $hash); not kept" }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($part)
    try {
        foreach ($e in $zip.Entries | Where-Object { $_.FullName -in 'SDL3.dll', 'LICENSE.txt' }) {
            $out = if ($e.FullName -eq 'LICENSE.txt') { Join-Path $To 'SDL3-license.txt' } else { $target }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $out, $true)
        }
    } finally { $zip.Dispose() }
    if (-not (Test-Path $target)) { throw 'the SDL3 zip has no SDL3.dll' }
    Write-Host "  SDL3 $Version in $To (licence: SDL3-license.txt beside it)"
} finally {
    Remove-Item $part -Force -ErrorAction SilentlyContinue
}
