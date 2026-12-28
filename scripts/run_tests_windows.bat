@echo off
rem Builds the scalar KCF kernels, the tracker and their tests with Visual Studio, and runs them.
rem Windows only, scalar only: RVV code and speed measurements need the RISC-V build (README.md).
setlocal
for %%i in ("%~dp0..") do set "ROOT=%%~fi"
set "OUT=%ROOT%\build\windows"

rem Find Visual Studio with the tool that its installer always puts here.
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
set "VS="
for /f "usebackq delims=" %%i in (`vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (
    echo Visual Studio with the "Desktop development with C++" workload was not found.
    exit /b 1
)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul

if not exist "%OUT%" mkdir "%OUT%"
pushd "%OUT%"
echo Building...
cl /nologo /MP /std:c++20 /permissive- /W3 /O2 /EHsc /arch:AVX2 /Fe:kcf_tests.exe ^
   /I "%ROOT%\lib\include" /I "%ROOT%\test\reference\include" ^
   /I "%ROOT%\test\framework\include" /I "%ROOT%\test\unit_test\include" ^
   "%ROOT%\test\reference\source\K*_scalar.cpp" "%ROOT%\test\reference\source\fft_scalar.cpp" ^
   "%ROOT%\test\reference\source\KCF_flow.cpp" ^
   "%ROOT%\test\unit_test\source\K*_test.cpp" "%ROOT%\test\unit_test\source\unit_tests.cpp" > build.log
if errorlevel 1 (
    type build.log
    echo BUILD FAILED
    popd
    exit /b 1
)

echo Running the tests...
"%OUT%\kcf_tests.exe" > tests.log
set "RESULT=%errorlevel%"
rem Show only problems and the summary; every single test is listed in tests.log.
findstr /v /c:"[ RUN " /c:"[ OK " tests.log
echo Full list: "%OUT%\tests.log"
popd
exit /b %RESULT%
