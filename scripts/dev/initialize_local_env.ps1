param(
    [string]$Destination = ".env"
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).Path
$template = Join-Path $root ".env.example"
$target = Join-Path $root $Destination

if (-not (Test-Path -LiteralPath $template)) {
    throw "Missing environment template: $template"
}

if (Test-Path -LiteralPath $target) {
    Write-Output "Environment file already exists: $target"
    exit 0
}

$password = ([Guid]::NewGuid().ToString("N") + [Guid]::NewGuid().ToString("N"))
$content = (Get-Content -LiteralPath $template -Raw).Replace("POSTGRES_PASSWORD=", "POSTGRES_PASSWORD=$password")
[System.IO.File]::WriteAllText($target, $content, [System.Text.UTF8Encoding]::new($false))
Write-Output "Created local environment file: $target"
