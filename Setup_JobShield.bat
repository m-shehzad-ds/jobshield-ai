@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto :folder_error
echo.
echo JobShield - first-time setup
echo Install in this folder only. Python 3.12 x64 and internet access are required.
echo.
if not exist "check_jobshield.py" goto :incomplete
set "JOBSHIELD_PY=.venv312\Scripts\python.exe"
if exist "%JOBSHIELD_PY%" goto :install
if exist ".venv312\" goto :incomplete_env

py -3.12 "check_jobshield.py" --check-python >nul 2>&1
if not errorlevel 1 goto :use_launcher
python "check_jobshield.py" --check-python >nul 2>&1
if not errorlevel 1 goto :use_python
goto :missing_python

:use_launcher
py -3.12 "check_jobshield.py" --check-source
if errorlevel 1 goto :failure
py -3.12 -m venv ".venv312"
if errorlevel 1 goto :venv_failure
goto :install

:use_python
python "check_jobshield.py" --check-source
if errorlevel 1 goto :failure
python -m venv ".venv312"
if errorlevel 1 goto :venv_failure

:install
"%JOBSHIELD_PY%" "check_jobshield.py" --check-source
if errorlevel 1 goto :failure
"%JOBSHIELD_PY%" "check_jobshield.py" --predict >nul 2>&1
if errorlevel 1 goto :pip_install
"%JOBSHIELD_PY%" -m pip --disable-pip-version-check check >nul 2>&1
if not errorlevel 1 goto :verified
:pip_install
echo [JobShield] Installing pinned dependencies into this folder...
"%JOBSHIELD_PY%" -m pip --disable-pip-version-check install --no-input --timeout 30 --retries 2 -r "requirements.txt"
if errorlevel 1 goto :pip_failure
"%JOBSHIELD_PY%" -m pip --disable-pip-version-check check
if errorlevel 1 goto :pip_failure
:verified
"%JOBSHIELD_PY%" "check_jobshield.py" --predict
if errorlevel 1 goto :failure
"%JOBSHIELD_PY%" -m streamlit --version
if errorlevel 1 goto :pip_failure
echo.
echo Setup passed. Open Start_JobShield.bat to run JobShield.
popd
pause
exit /b 0

:missing_python
echo [JobShield] Suitable Python not found. Install Python 3.12 x64 from python.org.
echo Select the Windows launcher or add Python to PATH, reopen this folder, and retry.
goto :failure
:incomplete
echo [JobShield] This release is incomplete. Extract the entire ZIP to a writable folder.
goto :failure
:incomplete_env
echo [JobShield] The existing .venv312 folder has no Python executable.
echo Rename it to .venv312_backup, then retry setup. Do not overwrite a known working setup.
goto :failure
:venv_failure
echo [JobShield] Could not create the local environment. Use a writable folder outside Program Files.
goto :failure
:pip_failure
echo [JobShield] Dependency installation or verification failed.
echo Check internet access and the Python output above, then rerun setup.
goto :failure
:folder_error
echo [JobShield] Could not open the extracted folder.
pause
exit /b 1
:failure
popd
pause
exit /b 1
