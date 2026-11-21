@echo off
rem Launch the sat-conjunction Streamlit app. Creates the virtual environment on first run.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv || goto :fail
    ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -q -e . pytest || goto :fail
)

echo Starting app at http://localhost:8501 (Ctrl+C to stop)
rem headless skips Streamlit's first-run email prompt; the browser is opened here instead
start "" http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run src\conj\app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
goto :eof

:fail
echo Setup failed. Make sure Python 3.10+ is installed and on PATH.
pause
exit /b 1
