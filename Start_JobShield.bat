@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto :folder_error
set "JOBSHIELD_PY=.venv312\Scripts\python.exe"
if not exist "%JOBSHIELD_PY%" goto :not_ready
if not exist "check_jobshield.py" goto :incomplete
if not exist "start_jobshield.py" goto :incomplete
"%JOBSHIELD_PY%" "start_jobshield.py"
if errorlevel 1 goto :server_error
popd
exit /b 0

:not_ready
echo [JobShield] Local Python environment not found. Run Setup_JobShield.bat first.
goto :failure
:incomplete
echo [JobShield] This release is incomplete. Extract the entire ZIP to a writable folder.
goto :failure
:server_error
echo [JobShield] The server did not start or stopped with an error.
echo Review the messages above, or run Check_JobShield.bat for details.
goto :failure
:folder_error
echo [JobShield] Could not open the extracted folder.
pause
exit /b 1
:failure
popd
pause
exit /b 1
