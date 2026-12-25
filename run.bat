@echo off
cd /d "%~dp0"
if exist .venv\installed.txt goto run
echo First run: installing packages. This can take several minutes.
py -3.13 -m venv .venv 2>nul || py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || goto nopython
.venv\Scripts\python -m pip install -r requirements.txt || goto failed
echo ok> .venv\installed.txt
:run
.venv\Scripts\python main.py %*
if errorlevel 1 pause
exit /b
:nopython
echo Python 3.11, 3.12 or 3.13 is required: https://www.python.org/downloads/windows/
pause
exit /b 1
:failed
echo Installation failed. See the error above.
pause
exit /b 1
