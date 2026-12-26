@echo off
cd /d "%~dp0"
if not exist .venv\installed.txt (
  echo Run run.bat once first, close the program, then run this file again.
  pause
  exit /b 1
)
echo Installing PyTorch with CUDA support. This downloads several GB.
.venv\Scripts\python -m pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132 || goto failed
.venv\Scripts\python -c "import sys, torch; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name() if ok else 'not available'); sys.exit(not ok)" || goto failed
echo Done. Select GPU in the program, or run: run.bat bench --game typing
pause
exit /b
:failed
echo GPU setup failed. Update the NVIDIA driver, or get the right command for your GPU:
echo https://pytorch.org/get-started/locally/
echo The CPU still works if PyTorch was installed.
pause
exit /b 1
