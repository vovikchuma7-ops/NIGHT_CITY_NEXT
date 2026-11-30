@echo off
setlocal
if not exist venv\Scripts\activate.bat (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)
echo WARNING: Image/3D dependencies are large and can consume many GB of disk space.
echo They may be unsuitable for PCs with 16 GB RAM, HDD storage, or unsupported GPUs.
echo This does not download the FLUX/TRELLIS model weights themselves.
choice /C YN /M "Continue installing the heavy image/3D Python stack"
if errorlevel 2 exit /b 0
call venv\Scripts\activate.bat
python -m pip install -r requirements-media.txt
if errorlevel 1 (
  echo [ERROR] Media dependency installation failed. Review the pip output.
  pause
  exit /b 1
)
echo Media dependencies installed. Model weights may still need separate downloads.
pause
