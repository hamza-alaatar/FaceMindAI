@echo off
setlocal
cd /d "%~dp0"
if not exist "release_v10\FaceMindAI\FaceMindAI.exe" (
    echo Once FaceMind_EXE_Olustur.bat dosyasini calistirin.
    pause
    exit /b 1
)
"release_v10\FaceMindAI\FaceMindAI.exe" --data-dir "%CD%\database" %*
if errorlevel 1 pause
