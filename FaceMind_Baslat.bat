@echo off
setlocal
cd /d "%~dp0"
if not exist "facemind_v09.py" (
    echo facemind_v09.py bulunamadi. Dosyalari FaceMindAI klasorune koyun.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo Python sanal ortami bulunamadi.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "facemind_v09.py"
if errorlevel 1 pause
endlocal
