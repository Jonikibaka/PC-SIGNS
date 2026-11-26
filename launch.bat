@echo off
setlocal
pushd "%~dp0" || (
    echo Could not open the application folder.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Follow the setup steps in README.md.
    popd
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m src.app %*
set "app_exit_code=%errorlevel%"
popd

if not "%app_exit_code%"=="0" (
    echo.
    echo PC-SIGNS exited with code %app_exit_code%.
    pause
)
exit /b %app_exit_code%
