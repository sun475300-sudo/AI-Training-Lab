@echo off
cd /d "%~dp0"
if not exist .venv\installed.txt (
  echo Run run.bat once first, close the program, then run this file again.
  pause
  exit /b 1
)
if exist "dist\AI-Training-Lab\results" (
  echo dist\AI-Training-Lab contains training records, and building deletes that folder.
  echo Move or rename the folder first, then run this file again.
  pause
  exit /b 1
)
.venv\Scripts\python -m pip install "pyinstaller>=6.22" || goto failed
.venv\Scripts\python -m PyInstaller --noconfirm lab.spec || goto failed
copy /y "docs\*.md" "dist\AI-Training-Lab\" >nul || goto failed
echo Done: dist\AI-Training-Lab
pause
exit /b
:failed
echo Build failed. See the error above.
pause
exit /b 1
