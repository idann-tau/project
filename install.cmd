@echo off
REM ===================================================================
REM  install.cmd - Windows 11. Double-click it.
REM
REM      install.cmd            what you need to RUN the localizer
REM      install.cmd train      ... plus ultralytics/torch, for training
REM
REM  Builds a Python environment INSIDE this folder (.venv) and installs into
REM  it. Nothing is installed system-wide, so this cannot disturb another
REM  Python on the machine and needs no administrator rights.
REM
REM  Running the localizer needs numpy and OpenCV only - torch is NOT pulled
REM  unless you ask for "train". Safe to repeat.
REM ===================================================================
setlocal
cd /d "%~dp0"
set "WANT_TRAIN=0"
if /i "%~1"=="train" set "WANT_TRAIN=1"
echo.
echo ============================================================
echo   Project 3446 - local install
echo   folder: %CD%
echo ============================================================
echo.

REM --- find a Python 3.9+ -------------------------------------------------
REM  'python3' on this project's machines has been an old 3.7 more than once,
REM  so the version is checked rather than assumed.
set "PY="
for %%P in (py python python3) do (
    if not defined PY (
        %%P -c "import sys; sys.exit(0 if sys.version_info[:2]>=(3,9) else 1)" >nul 2>&1
        if not errorlevel 1 set "PY=%%P"
    )
)
if not defined PY (
    echo [X] No Python 3.9 or newer was found on this machine.
    echo     Install one from https://www.python.org/downloads/ and tick
    echo     "Add python.exe to PATH", then run this file again.
    pause & exit /b 1
)
for /f "delims=" %%V in ('%PY% -c "import sys;print(sys.version.split()[0])"') do set "PYVER=%%V"
echo [1/4] Python %PYVER% found (%PY%)

REM --- the environment, inside the project --------------------------------
if exist ".venv\Scripts\python.exe" (
    echo [2/4] .venv already here, reusing it
) else (
    echo [2/4] creating .venv ...
    %PY% -m venv .venv || (echo [X] could not create .venv & pause & exit /b 1)
)
set "VPY=%CD%\.venv\Scripts\python.exe"

echo [3/4] installing dependencies ^(a few minutes the first time^) ...
"%VPY%" -m pip install --upgrade pip --quiet
"%VPY%" -m pip install -r "idan_handoff_2026-10-22\localizer\requirements.txt" || (
    echo [X] install failed - see the message above & pause & exit /b 1
)
if "%WANT_TRAIN%"=="1" (
    echo       + training packages ^(ultralytics pulls torch, ~2 GB^) ...
    "%VPY%" -m pip install -r "idan_handoff_2026-10-22\localizer\requirements-train.txt" || (
        echo [X] install failed & pause & exit /b 1
    )
)

echo [4/4] checking ...
"%VPY%" -c "import cv2, numpy; print('    OpenCV', cv2.__version__, ' numpy', numpy.__version__)" || (
    echo [X] the packages did not import & pause & exit /b 1
)

echo.
echo ============================================================
echo   Done. Use this Python for everything in the project:
echo.
echo     .venv\Scripts\activate
echo     cd idan_handoff_2026-10-22\localizer
echo     python code\run.py configs\idan_check3.json --no-show
echo.
echo   'activate' once per terminal window. After it, plain 'python'
echo   is the project's own - no need to remember python vs python3.
echo ============================================================
echo.
pause
