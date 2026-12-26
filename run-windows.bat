@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "SETUP=0"
set "CHECK=0"
set "OFFLINE=0"
set "TOOL_ARGS="

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--setup" (set "SETUP=1" & shift & goto parse_args)
if /i "%~1"=="--check" (set "CHECK=1" & shift & goto parse_args)
if /i "%~1"=="--offline" (set "OFFLINE=1" & shift & goto parse_args)
if /i "%~1"=="--help" (echo usage: run-windows.bat [--setup] [--check] [--offline] [exocat arguments...] & exit /b 0)
if /i "%~1"=="-h" (echo usage: run-windows.bat [--setup] [--check] [--offline] [exocat arguments...] & exit /b 0)
set "ARG=%~1"
if "!ARG:~0,2!"=="--" (
    echo unknown launcher flag: %~1 1>&2
    exit /b 2
)
set "TOOL_ARGS=!TOOL_ARGS! %~1"
shift
goto parse_args

:args_done

if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
    set "UV_TARGET=aarch64-pc-windows-msvc"
) else (
    set "UV_TARGET=x86_64-pc-windows-msvc"
)

set "UV_DIR=%ROOT%\runtime\uv"
set "UV_BIN=%UV_DIR%\uv.exe"
set "UV_URL=https://github.com/astral-sh/uv/releases/latest/download/uv-%UV_TARGET%.zip"
set "MAIN_ENV=%ROOT%\runtime\main"
set "EXPORT_ENV=%ROOT%\runtime\export"
set "EXPORT_PROJECT=%ROOT%\envs\export-torch2.7.1"

set "UV_CACHE_DIR=%ROOT%\runtime\cache"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\runtime\python"
if not defined UV_PYTHON_PREFERENCE set "UV_PYTHON_PREFERENCE=only-managed"

set "OFFLINE_FLAG="
if "%OFFLINE%"=="1" set "OFFLINE_FLAG=--offline"

if "%CHECK%"=="1" (
    call :check_environments
    exit /b !ERRORLEVEL!
)

if not exist "%UV_BIN%" (
    if "%OFFLINE%"=="1" (
        echo offline mode: uv is not installed in runtime\uv 1>&2
        exit /b 1
    )
    if not exist "%UV_DIR%" mkdir "%UV_DIR%"
    set "UV_ZIP=%UV_DIR%\.uv-download.zip"
    set "UV_EXTRACT=%UV_DIR%\.uv-extract"
    echo downloading uv... 1>&2
    where curl.exe >nul 2>nul
    if !ERRORLEVEL! equ 0 (
        curl.exe -fsSL "%UV_URL%" -o "!UV_ZIP!"
    ) else (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -UseBasicParsing -Uri '%UV_URL%' -OutFile '%UV_ZIP%'"
    )
    if not exist "!UV_ZIP!" (
        echo failed to download uv from %UV_URL% 1>&2
        exit /b 1
    )
    if exist "!UV_EXTRACT%" rmdir /s /q "!UV_EXTRACT!"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%UV_ZIP%' -DestinationPath '%UV_EXTRACT%' -Force"
    for /r "!UV_EXTRACT!" %%F in (uv.exe) do (
        if not exist "%UV_BIN%" copy /y "%%F" "%UV_BIN%" >nul
    )
    if not exist "%UV_BIN%" (
        echo downloaded uv archive did not contain uv.exe 1>&2
        exit /b 1
    )
    if exist "!UV_ZIP!" del /q "!UV_ZIP!"
    if exist "!UV_EXTRACT%" rmdir /s /q "!UV_EXTRACT!"
)

"%UV_BIN%" python install 3.13 --no-bin --no-registry %OFFLINE_FLAG%
if errorlevel 1 (
    if "%OFFLINE%"=="1" echo offline mode: Python 3.13 is not installed in runtime\python; run once without --offline 1>&2
    exit /b 1
)

pushd "%ROOT%"
set "UV_PROJECT_ENVIRONMENT=%MAIN_ENV%"
"%UV_BIN%" sync --frozen --no-dev %OFFLINE_FLAG%
set "SYNC_MAIN=%ERRORLEVEL%"
popd
if not "%SYNC_MAIN%"=="0" (
    if "%OFFLINE%"=="1" echo offline mode: the main environment is incomplete; run once without --offline 1>&2
    exit /b 1
)

pushd "%EXPORT_PROJECT%"
set "UV_PROJECT_ENVIRONMENT=%EXPORT_ENV%"
"%UV_BIN%" sync --frozen --no-dev %OFFLINE_FLAG%
set "SYNC_EXPORT=%ERRORLEVEL%"
popd
if not "%SYNC_EXPORT%"=="0" (
    if "%OFFLINE%"=="1" echo offline mode: the export environment is incomplete; run once without --offline 1>&2
    exit /b 1
)

if not exist "%ROOT%\_work" mkdir "%ROOT%\_work"

if "%SETUP%"=="1" (
    echo exocat environment ready
    exit /b 0
)

set "UV_PROJECT_ENVIRONMENT=%MAIN_ENV%"
"%UV_BIN%" run --no-sync %OFFLINE_FLAG% --project "%ROOT%" exocat !TOOL_ARGS!
exit /b %ERRORLEVEL%

:check_environments
if not exist "%UV_BIN%" (
    echo check failed: uv is not installed in runtime\uv 1>&2
    exit /b 1
)
pushd "%ROOT%"
set "UV_PROJECT_ENVIRONMENT=%MAIN_ENV%"
"%UV_BIN%" sync --check --frozen --no-dev %OFFLINE_FLAG%
if errorlevel 1 (
    popd
    echo check failed: main environment does not match uv.lock 1>&2
    exit /b 1
)
"%UV_BIN%" run --no-sync %OFFLINE_FLAG% --project "%ROOT%" python -c "import exocat, torch, OpenImageIO" >nul 2>nul
if errorlevel 1 (
    popd
    echo check failed: main environment cannot import exocat, torch and OpenImageIO 1>&2
    exit /b 1
)
popd
pushd "%EXPORT_PROJECT%"
set "UV_PROJECT_ENVIRONMENT=%EXPORT_ENV%"
"%UV_BIN%" sync --check --frozen --no-dev %OFFLINE_FLAG%
if errorlevel 1 (
    popd
    echo check failed: export environment does not match uv.lock 1>&2
    exit /b 1
)
"%UV_BIN%" run --no-sync %OFFLINE_FLAG% --project "%EXPORT_PROJECT%" python -c "import torch; assert torch.__version__.split('+')[0] == '2.7.1'" >nul 2>nul
if errorlevel 1 (
    popd
    echo check failed: export environment is not torch 2.7.1 1>&2
    exit /b 1
)
popd
if not exist "%ROOT%\_work" (
    echo check failed: _work folder is missing; run --setup first 1>&2
    exit /b 1
)
echo exocat environment ok
exit /b 0
