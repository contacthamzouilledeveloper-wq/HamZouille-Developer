@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM NeuralBooster - Script de compilation MSVC LOCAL (Windows 10/11 x64)
REM Necessite Visual Studio 2022.
REM Si vous ne voulez PAS installer Visual Studio, lancez plutot :
REM   COMPILATION_CLOUD_SANS_VS.bat
REM ============================================================================

set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=Release"

if /I "%CONFIG%"=="Clean" (
    if exist "%~dp0build" (
        echo [INFO] Suppression du dossier build...
        rmdir /S /Q "%~dp0build"
    )
    echo [OK] Nettoyage termine.
    pause
    exit /b 0
)

if /I NOT "%CONFIG%"=="Release" if /I NOT "%CONFIG%"=="Debug" (
    echo [ERREUR] Configuration invalide "%CONFIG%". Utilisez Release, Debug ou Clean.
    pause
    exit /b 1
)

echo ============================================================================
echo  NeuralBooster Build LOCAL - Configuration : %CONFIG% (x64)
echo  (Pour compiler SANS Visual Studio : lancez COMPILATION_CLOUD_SANS_VS.bat)
echo ============================================================================

REM 1. Localisation de Visual Studio 2022 via vswhere
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo.
    echo [INFO] Visual Studio 2022 n'est pas installe sur ce PC.
    echo [ASTUCE] Vous n'avez PAS besoin de l'installer !
    echo          Fermez cette fenetre et lancez : COMPILATION_CLOUD_SANS_VS.bat
    echo.
    pause
    exit /b 1
)

for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    set "VS_PATH=%%i"
)

if not defined VS_PATH (
    echo.
    echo [ERREUR] Toolchain MSVC x64 introuvable.
    echo [ASTUCE] Si vous ne voulez pas Visual Studio, lancez : COMPILATION_CLOUD_SANS_VS.bat
    echo.
    pause
    exit /b 1
)

echo [INFO] Visual Studio detecte : %VS_PATH%
call "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo [ERREUR] Echec de l'initialisation de vcvars64.bat.
    pause
    exit /b 1
)

REM 2. Verification CMake
where cmake >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] cmake.exe introuvable dans le PATH. Installez CMake 3.24+.
    echo [ASTUCE] Sans rien installer, utilisez : COMPILATION_CLOUD_SANS_VS.bat
    pause
    exit /b 1
)

REM 3. Verification CUDA Toolkit
if not defined CUDA_PATH (
    echo [ERREUR] Variable d'environnement CUDA_PATH absente. Installez NVIDIA CUDA Toolkit 12.x.
    echo [ASTUCE] Sans rien installer, utilisez : COMPILATION_CLOUD_SANS_VS.bat
    pause
    exit /b 1
)
if not exist "%CUDA_PATH%\include\cuda_runtime.h" (
    echo [ERREUR] Headers CUDA introuvables dans "%CUDA_PATH%\include".
    pause
    exit /b 1
)
echo [INFO] CUDA Toolkit detecte : %CUDA_PATH%

REM 4. Detection optionnelle du SDK TensorRT
set "TRT_ARGS="
if defined TENSORRT_ROOT (
    echo [INFO] TensorRT SDK detecte : %TENSORRT_ROOT%
    set "TRT_ARGS=-DTENSORRT_ROOT="%TENSORRT_ROOT%""
) else (
    echo [WARN] Variable TENSORRT_ROOT non definie : Module 3 sera compile sans runtime TensorRT.
)

REM 5. Choix du generateur (Ninja recommande, sinon VS 17 2022)
set "GEN_ARGS=-G "Visual Studio 17 2022" -A x64"
set "BUILD_DIR=%~dp0build\vs2022"
where ninja >nul 2>nul
if not errorlevel 1 (
    set "GEN_ARGS=-G Ninja -DCMAKE_BUILD_TYPE=%CONFIG%"
    set "BUILD_DIR=%~dp0build\ninja-%CONFIG%"
    echo [INFO] Generateur selectionne : Ninja
) else (
    echo [INFO] Generateur selectionne : Visual Studio 17 2022 ^(x64^)
)

REM 6. Configuration CMake
echo [INFO] Configuration CMake...
cmake -S "%~dp0." -B "%BUILD_DIR%" %GEN_ARGS% -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCUDAToolkit_ROOT="%CUDA_PATH%" %TRT_ARGS%
if errorlevel 1 (
    echo [ERREUR] Echec de la configuration CMake.
    pause
    exit /b 1
)

REM 7. Compilation
echo [INFO] Compilation complete des Modules 1 a 5...
cmake --build "%BUILD_DIR%" --config %CONFIG% --parallel
if errorlevel 1 (
    echo [ERREUR] Echec de la compilation.
    pause
    exit /b 1
)

set "OUT_DIR=%BUILD_DIR%\bin\%CONFIG%"
if not exist "%OUT_DIR%\NeuralBoosterLauncher.exe" (
    set "OUT_DIR=%BUILD_DIR%\bin"
)

echo.
echo ============================================================================
echo [OK] Compilation reussie !
echo   Lanceur     (.exe) : %OUT_DIR%\NeuralBoosterLauncher.exe
echo   Hook        (.dll) : %OUT_DIR%\NeuralBoosterHook.dll
echo   NTC Tool    (.exe) : %OUT_DIR%\NeuralNtcTool.exe
echo   TRT Builder (.exe) : %OUT_DIR%\NeuralTrtBuilder.exe
echo ============================================================================
pause
exit /b 0
