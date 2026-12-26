@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto missing
for %%F in (facemind_v10.py core\face_engine.py database\face_store.py models\yunet.onnx models\sface.onnx assets\facemind.ico assets\facemind.png assets\facemind_splash.png) do if not exist "%%F" (
    echo Eksik dosya: %%F
    goto fail
)
if exist "release_v10\FaceMindAI" (
    echo Onceki EXE klasoru mevcut. Verileri korumak icin uzerine yazilmayacak.
    echo Yeni derleme icin once release_v10 klasorunu yeniden adlandirin.
    goto fail
)
"%PY%" -m pip install pyinstaller
if errorlevel 1 goto fail
"%PY%" -m PyInstaller --noconfirm --clean --onedir --windowed --name FaceMindAI --icon "assets\facemind.ico" --add-data "assets;assets" --distpath "release_v10" --workpath "build_v10" --specpath "build_v10" "facemind_v10.py"
if errorlevel 1 goto fail
if not exist "release_v10\FaceMindAI\FaceMindAI.exe" goto fail
mkdir "release_v10\FaceMindAI\models" 2>nul
copy /y "models\yunet.onnx" "release_v10\FaceMindAI\models\yunet.onnx" >nul
if errorlevel 1 goto fail
copy /y "models\sface.onnx" "release_v10\FaceMindAI\models\sface.onnx" >nul
if errorlevel 1 goto fail
mkdir "release_v10\FaceMindAI\database" 2>nul
echo.
echo EXE olusturuldu: release_v10\FaceMindAI\FaceMindAI.exe
echo Dagitim klasorune biyometrik veriler kopyalanmadi.
echo Mevcut hafiza ile acmak icin FaceMind_EXE_Baslat.bat kullanin.
pause
exit /b 0
:missing
echo Python sanal ortami bulunamadi.
:fail
echo Paketleme tamamlanamadi. Yukaridaki hata mesajini kontrol edin.
pause
exit /b 1
