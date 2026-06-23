param(
    [switch]$Install,
    [string]$ChocolateyPackage = "postgresql",
    [string]$PostgresPassword = $env:POSTGRES_PASSWORD
)

$ErrorActionPreference = "Stop"

function Write-Status {
    param([string]$Name, [bool]$Ok, [string]$Detail)
    $prefix = if ($Ok) { "PASS" } else { "WARN" }
    Write-Output "$prefix ${Name}: $Detail"
}

$psql = Get-Command psql -ErrorAction SilentlyContinue
$postgres = Get-Command postgres -ErrorAction SilentlyContinue
$docker = Get-Command docker -ErrorAction SilentlyContinue
$choco = Get-Command choco -ErrorAction SilentlyContinue
$winget = Get-Command winget -ErrorAction SilentlyContinue

Write-Status "psql" ([bool]$psql) ($(if ($psql) { $psql.Source } else { "not on PATH" }))
Write-Status "postgres" ([bool]$postgres) ($(if ($postgres) { $postgres.Source } else { "not on PATH" }))
Write-Status "docker" ([bool]$docker) ($(if ($docker) { $docker.Source } else { "not on PATH" }))
Write-Status "choco" ([bool]$choco) ($(if ($choco) { $choco.Source } else { "not on PATH" }))
Write-Status "winget" ([bool]$winget) ($(if ($winget) { $winget.Source } else { "not on PATH" }))

if ($psql -and $postgres) {
    Write-Output "PostgreSQL native tools are already available."
    exit 0
}

if (-not $Install) {
    Write-Output "PostgreSQL is not installed natively. Runtime Postgres support remains configured via ADVISORY_DATABASE_URL and docker-compose.advisory.yml."
    Write-Output "To attempt a native install with Chocolatey, rerun: powershell -ExecutionPolicy Bypass -File scripts\install_or_check_postgres.ps1 -Install"
    exit 0
}

if (-not $choco) {
    Write-Error "Chocolatey is not available, so this script cannot run the non-interactive PostgreSQL install."
}

if ([string]::IsNullOrWhiteSpace($PostgresPassword)) {
    Write-Error "Set POSTGRES_PASSWORD or pass -PostgresPassword before requesting a native PostgreSQL install."
}

Write-Output "Installing PostgreSQL via Chocolatey package '$ChocolateyPackage'. This may require an elevated shell."
choco install $ChocolateyPackage -y --params "/Password:$PostgresPassword"

$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
$psqlAfter = Get-Command psql -ErrorAction SilentlyContinue
$postgresAfter = Get-Command postgres -ErrorAction SilentlyContinue
Write-Status "psql_after_install" ([bool]$psqlAfter) ($(if ($psqlAfter) { $psqlAfter.Source } else { "not on PATH after install" }))
Write-Status "postgres_after_install" ([bool]$postgresAfter) ($(if ($postgresAfter) { $postgresAfter.Source } else { "not on PATH after install" }))

if (-not ($psqlAfter -and $postgresAfter)) {
    Write-Error "PostgreSQL install command completed but native tools are not visible on PATH. Restart the shell or inspect Chocolatey output."
}
