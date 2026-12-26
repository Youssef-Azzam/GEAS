@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "python="
for %%P in (".venv\Scripts\python.exe" "python" "py -3.13" "py -3.12" "py -3.11" "py -3.10") do (
  %%~P -c "import sys; sys.exit(not (3,10)<=sys.version_info[:2]<=(3,13))" >nul 2>&1
  if not errorlevel 1 (
    set "python=%%~P"
    goto run
  )
)
echo Install Python 3.10-3.13 with pip and venv.
if "%~1"=="" pause
exit /b 1
:run
%python% tools\setup_geas.py %*
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%
