@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto :folder_error
set "JOBSHIELD_PY=.venv312\Scripts\python.exe"
if not exist "%JOBSHIELD_PY%" goto :not_ready
if not exist "check_jobshield.py" goto :incomplete
"%JOBSHIELD_PY%" "check_jobshield.py" --predict
if errorlevel 1 goto :failure
"%JOBSHIELD_PY%" -m pip --disable-pip-version-check check
if errorlevel 1 goto :failure
"%JOBSHIELD_PY%" -m streamlit --version
if errorlevel 1 goto :failure
echo [JobShield] Preflight and trusted model prediction passed. Run Start_JobShield.bat to open the app.
popd
pause
exit /b 0

:not_ready
echo [JobShield] Local Python environment not found. Run Setup_JobShield.bat first.
goto :failure
:incomplete
echo [JobShield] This release is incomplete. Extract the entire ZIP to a writable folder.
goto :failure
:folder_error
echo [JobShield] Could not open the extracted folder.
pause
exit /b 1
:failure
popd
pause
exit /b 1
