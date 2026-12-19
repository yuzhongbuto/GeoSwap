@echo off
setlocal
cd /d "%~dp0"
where cl.exe >nul 2>nul
if not errorlevel 1 goto compile
for /f "usebackq tokens=*" %%v in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%v"
if not defined VSINSTALL exit /b 1
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
:compile
if not exist build mkdir build
pushd build
cl /nologo /O2 /EHsc /std:c++17 /DNDEBUG /DCERT=1 /DSAMPLE=0 /DVALIDATE17=0 ../src/solver.cpp /Fe:solve.exe
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /DNDEBUG /DCERT=1 /DSAMPLE=1 /DVALIDATE17=0 ../src/solver.cpp /Fe:collect.exe
if errorlevel 1 exit /b 1
popd
