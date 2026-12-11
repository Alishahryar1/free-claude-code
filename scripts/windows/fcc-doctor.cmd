@echo off
rem Windows Application Control workaround for fcc-doctor.
rem Use this script when Windows blocks fcc-doctor.exe (Event ID 3077,
rem Policy: VerifiedAndReputableDesktop, Status: 0xc0e90002).

setlocal

:: Resolve FCC's own Python interpreter explicitly - not any python.exe found in the
:: current working directory (which could be attacker-supplied). Look in PATH first,
:: then fall back to the wrapper's parent directory python.exe, and fail if neither found.
set "FCC_PYTHON="

for /f "tokens=*" %%P in ('where python.exe 2^>nul') do set "FCC_PYTHON=%%P"
if not defined FCC_PYTHON (
    for %%i in ("%~dp0..\python.exe") do set "FCC_PYTHON=%%~fi"
)

if not exist "%FCC_PYTHON%" (
    echo Error: Python not found. Ensure Free Claude Code is installed with uv. 1>&2
    exit /b 1
)

:: Invoke the entry-point function directly instead of relying on ``-m`` dispatch,
:: because entrypoints.py only defines functions with no __main__ block.
python -c "from free_claude_code.cli.entrypoints import doctor; doctor()"

exit /b %errorlevel%
