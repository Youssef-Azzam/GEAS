[CmdletBinding()]
param(
    [switch]$RunArtifactTests
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Invoke-Checked {
    param([scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Release check failed with exit code $LASTEXITCODE."
    }
}

Push-Location $root
try {
    if (-not (Test-Path -LiteralPath ".env") -and -not $env:POSTGRES_PASSWORD) {
        & .\scripts\dev\initialize_local_env.ps1
    }

    Invoke-Checked { & .\.venv\Scripts\python.exe -m ruff check apps implementation_root packages poster_results_redesign scripts src tests --select F,E9,B018 }
    Invoke-Checked { & .\.venv\Scripts\python.exe -m compileall -q apps implementation_root packages poster_results_redesign scripts src tests }
    Invoke-Checked { & .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider }
    Invoke-Checked { & .\.venv\Scripts\python.exe scripts\verification\verify_public_release.py }

    Push-Location dashboard
    try {
        Invoke-Checked { npm audit --audit-level=high }
        Invoke-Checked { npm run lint }
        Invoke-Checked { npm test }
        $env:DASHBOARD_SKIP_PHASE_EXPORT = "1"
        Invoke-Checked { npm run build }
    }
    finally {
        Pop-Location
    }

    Invoke-Checked { docker compose -f docker-compose.advisory.yml config --quiet }

    if ($RunArtifactTests) {
        $env:GEAS_RUN_ARTIFACT_TESTS = "1"
        Invoke-Checked { & .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -m artifact_integration }
    }
}
finally {
    Pop-Location
}
