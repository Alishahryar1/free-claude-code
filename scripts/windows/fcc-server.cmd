@echo off
rem Windows Application Control workaround for fcc-server.
rem Use this script when Windows blocks fcc-server.exe (Event ID 3077,
rem Policy: VerifiedAndReputableDesktop, Status: 0xc0e90002).
setlocal

set "FCC_MODULE=free_claude_code.cli.entrypoints:serve"
set "FCC_COMMAND=fcc-server"

for %%i in ("%~dp0..\python.exe") do set "FCC_PYTHON=%%~fi"
if not exist "%FCC_PYTHON%" (
    for %%i in ("python.exe") do set "FCC_PYTHON=%%~fi"
)
if not exist "%FCC_PYTHON%" (
    echo Error: Python not found. Ensure Free Claude Code is installed with uv. 1>&2
    exit /b 1
)

"%FCC_PYTHON%" -m free_claude_code.cli.entrypoints serve %*
exit /b %errorlevel%
