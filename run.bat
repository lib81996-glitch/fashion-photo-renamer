@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHON_EXE=py"
set "PYTHON_ARGS=-3"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
    set "PYTHON_ARGS="
    goto run
)
where py.exe >nul 2>nul
if not errorlevel 1 goto run
where python.exe >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3 with tkinter first.
    pause
    exit /b 1
)
set "PYTHON_EXE=python"
set "PYTHON_ARGS="

:run
"%PYTHON_EXE%" %PYTHON_ARGS% "smart_rename_by_pose.py" %*
if not errorlevel 1 exit /b 0
echo The command failed. Check the error above and see README.md.
pause
exit /b 1
