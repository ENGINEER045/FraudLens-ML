@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto check
for %%V in (3.11 3.12 3.13 3.10) do (
  py -%%V -c "import sys" >nul 2>&1 && (
    py -%%V -m venv .venv || goto failed
    goto check
  )
)
python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)" || goto missing
python -m venv .venv || goto failed
:check
echo Checking FraudLens packages...
"%PY%" -c "import flask,sklearn,numpy,pandas,joblib,threadpoolctl" >nul 2>&1 && goto run
"%PY%" -m pip install -r requirements.txt || goto failed
:run
echo Starting FraudLens. First launch trains two classifiers locally.
"%PY%" app.py || goto failed
exit /b 0
:missing
echo Install Python 3.11 or 3.12 x64 and select Add Python to PATH.
:failed
echo Check README.md and the message above.
pause
exit /b 1
