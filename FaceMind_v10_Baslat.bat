@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python sanal ortami bulunamadi.
    pause
    exit /b 1
)
if not exist "facemind_v10.py" (
    echo facemind_v10.py bulunamadi.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "facemind_v10.py" %*
if errorlevel 1 pause
