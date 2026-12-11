@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo === CT Reader: сборка .exe ===
where python >nul 2>nul || (echo Python не найден. Установите Python 3.10+ с python.org и включите "Add to PATH". & pause & exit /b 1)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 (echo Ошибка установки зависимостей. & pause & exit /b 1)
if not exist demo_ct (python make_demo.py demo_ct)
if not exist demo_brain (python make_demo_brain.py demo_brain)
python -m PyInstaller --noconfirm --clean ct_reader.spec
if errorlevel 1 (echo Сборка не удалась. & pause & exit /b 1)
echo.
echo Готово: "dist\CT Reader\CT Reader.exe"
echo Можно скопировать папку dist\CT Reader целиком на другой компьютер.
pause
