@echo off
rem Build pscan.exe with nvcc and the Visual Studio 2022 C++ compiler.
setlocal
cd /d "%~dp0"

if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo nvcc not found under "%CUDA_PATH%". Install the CUDA Toolkit first.
    exit /b 1
)

set "VSDIR="
pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
for /f "usebackq delims=" %%i in (`.\vswhere.exe -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
popd
if not defined VSDIR (
    echo Visual Studio 2022 C++ build tools not found.
    exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

if not exist build mkdir build
"%CUDA_PATH%\bin\nvcc.exe" -std=c++17 -O3 -arch=native -Xcompiler "/O2 /EHsc /std:c++17 /Zc:preprocessor" -Iinclude src\main.cu src\scan.cu src\apps.cu -o build\pscan.exe
if errorlevel 1 exit /b 1
echo Built build\pscan.exe
