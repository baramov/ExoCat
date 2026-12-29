@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "SETUP=0"
set "CHECK=0"
set "OFFLINE=0"
set "ASSUME_YES=0"
set "TOOL_ARGS="

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--setup" (set "SETUP=1" & shift & goto parse_args)
if /i "%~1"=="--check" (set "CHECK=1" & shift & goto parse_args)
if /i "%~1"=="--offline" (set "OFFLINE=1" & shift & goto parse_args)
if /i "%~1"=="--yes" (set "ASSUME_YES=1" & shift & goto parse_args)
if /i "%~1"=="--help" (echo usage: run-windows.bat [--setup] [--check] [--offline] [--yes] [exocat arguments...] & exit /b 0)
if /i "%~1"=="-h" (echo usage: run-windows.bat [--setup] [--check] [--offline] [--yes] [exocat arguments...] & exit /b 0)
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
set "DOWNLOAD_SIZE_MB=600"
set "DISK_SPACE_GB=4"

set "UV_CACHE_DIR=%ROOT%\runtime\cache"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\runtime\python"
if not defined UV_PYTHON_PREFERENCE set "UV_PYTHON_PREFERENCE=only-managed"

set "OFFLINE_FLAG="
if "%OFFLINE%"=="1" set "OFFLINE_FLAG=--offline"

if "%CHECK%"=="1" (
    call :check_environments
    exit /b !ERRORLEVEL!
)

call :environment_ready
if not errorlevel 1 goto env_ready

if "%OFFLINE%"=="1" goto install
if "%SETUP%"=="1" goto check_space
if "%ASSUME_YES%"=="1" goto check_space

call :interactive_check
set "PROMPT_RC=!ERRORLEVEL!"
if "!PROMPT_RC!"=="2" exit /b 1
if "!PROMPT_RC!"=="3" goto non_interactive
if "!PROMPT_RC!"=="1" goto cancelled
goto install

:check_space
call :require_free_space
if errorlevel 1 exit /b 1
goto install

:non_interactive
echo ExoCat runtime environment is not installed. 1>&2
echo Run the launcher with --setup to install it, or --yes to install and start. 1>&2
exit /b 1

:cancelled
echo Installation cancelled. ExoCat was not started. 1>&2
echo Run the launcher again or use --setup to install the environment. 1>&2
exit /b 0

:env_ready
if not exist "%ROOT%\_work" mkdir "%ROOT%\_work"
goto after_install

:install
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
    if exist "!UV_EXTRACT!" rmdir /s /q "!UV_EXTRACT!"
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

call :environment_ready
if errorlevel 1 (
    echo installation failed: the runtime environment is not ready 1>&2
    exit /b 1
)
"%UV_BIN%" cache clean >nul 2>nul
if errorlevel 1 echo warning: failed to clear the uv cache 1>&2
if not exist "%ROOT%\_work" mkdir "%ROOT%\_work"

:after_install
if "%SETUP%"=="1" (
    echo exocat environment ready
    exit /b 0
)

set "UV_PROJECT_ENVIRONMENT=%MAIN_ENV%"
"%UV_BIN%" run --no-sync %OFFLINE_FLAG% --project "%ROOT%" exocat !TOOL_ARGS!
exit /b %ERRORLEVEL%

:environment_ready
if not exist "%UV_BIN%" exit /b 1
pushd "%ROOT%"
set "UV_PROJECT_ENVIRONMENT=%MAIN_ENV%"
"%UV_BIN%" sync --check --frozen --no-dev %OFFLINE_FLAG% >nul 2>nul
if errorlevel 1 (
    popd
    exit /b 1
)
"%UV_BIN%" run --no-sync %OFFLINE_FLAG% --project "%ROOT%" python -c "import exocat, torch, OpenImageIO" >nul 2>nul
if errorlevel 1 (
    popd
    exit /b 1
)
popd
pushd "%EXPORT_PROJECT%"
set "UV_PROJECT_ENVIRONMENT=%EXPORT_ENV%"
"%UV_BIN%" sync --check --frozen --no-dev %OFFLINE_FLAG% >nul 2>nul
if errorlevel 1 (
    popd
    exit /b 1
)
"%UV_BIN%" run --no-sync %OFFLINE_FLAG% --project "%EXPORT_PROJECT%" python -c "import torch; assert torch.__version__.split('+')[0] == '2.7.1'" >nul 2>nul
if errorlevel 1 (
    popd
    exit /b 1
)
popd
exit /b 0

:read_free_space
set "AVAIL_MB="
set "FREE_LABEL=unknown"
for /f "usebackq tokens=1,2 delims=|" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$f=[System.IO.DriveInfo]::new('%~d0').AvailableFreeSpace; Write-Output (('{0:F1}' -f ($f/1GB)) + '|' + [math]::Floor($f/1MB))" 2^>nul`) do (
    set "FREE_LABEL=~%%A GB"
    set "AVAIL_MB=%%B"
)
if defined AVAIL_MB (
    for /f "delims=0123456789" %%x in ("!AVAIL_MB!") do set "AVAIL_MB="
)
if not defined AVAIL_MB set "FREE_LABEL=unknown"
exit /b 0

:print_insufficient_space
echo. 1>&2
echo Not enough free disk space for the ExoCat runtime environment. 1>&2
echo. 1>&2
echo Install location: %ROOT%\runtime 1>&2
echo Required:         ~%DISK_SPACE_GB% GB 1>&2
echo Free space:       !FREE_LABEL! 1>&2
echo. 1>&2
echo Free up space and run the launcher again. 1>&2
exit /b 0

:require_free_space
call :read_free_space
if not defined AVAIL_MB exit /b 0
set /a REQUIRED_MB=DISK_SPACE_GB*1024
if !AVAIL_MB! LSS !REQUIRED_MB! (
    call :print_insufficient_space
    exit /b 1
)
exit /b 0

:interactive_check
powershell -NoProfile -ExecutionPolicy Bypass -Command "if ([Console]::IsInputRedirected) { exit 3 }" >nul 2>nul
if errorlevel 1 exit /b 3
call :read_free_space
if defined AVAIL_MB (
    set /a REQUIRED_MB=DISK_SPACE_GB*1024
    if !AVAIL_MB! LSS !REQUIRED_MB! (
        call :print_insufficient_space
        exit /b 2
    )
)
set /a DL_WHOLE=DOWNLOAD_SIZE_MB/1000
set /a DL_TENTHS=DOWNLOAD_SIZE_MB/100
set /a DL_FRAC=DL_TENTHS-DL_WHOLE*10
set "DOWNLOAD_LABEL=~!DL_WHOLE!.!DL_FRAC! GB"
set "HEADLINE=ExoCat runtime environment will be installed."
set "DOWNLOAD_TEXT=!DOWNLOAD_LABEL!"
set "PARTIAL="
if exist "%UV_DIR%" set "PARTIAL=1"
if exist "%UV_PYTHON_INSTALL_DIR%" set "PARTIAL=1"
if exist "%MAIN_ENV%" set "PARTIAL=1"
if exist "%EXPORT_ENV%" set "PARTIAL=1"
if exist "%UV_CACHE_DIR%" set "PARTIAL=1"
if defined PARTIAL (
    set "HEADLINE=ExoCat runtime environment will be installed or repaired."
    set "DOWNLOAD_TEXT=at most !DOWNLOAD_LABEL!"
)
echo.
echo !HEADLINE!
echo.
echo Install location: %ROOT%\runtime
echo Download:         !DOWNLOAD_TEXT!
echo Disk space:       ~%DISK_SPACE_GB% GB
echo Free space:       !FREE_LABEL!
echo.
echo The launcher downloads uv, Python 3.13 and packages for the main
echo and export environments, then clears the download cache. Internet access is required.
echo.
<nul set /p "=Install now? [Y/N] "
powershell -NoProfile -ExecutionPolicy Bypass -Command "while ($true) { $k = [Console]::ReadKey($true); if ($k.Key -eq 'Enter') { exit 0 }; $c = [int]$k.KeyChar; if (@(121,89,1085,1045) -contains $c) { exit 0 }; if (@(110,78,1090,1058) -contains $c) { exit 1 } }"
set "KEY_RC=!ERRORLEVEL!"
echo.
if "!KEY_RC!"=="0" exit /b 0
exit /b 1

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
