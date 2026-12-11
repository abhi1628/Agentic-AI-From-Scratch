@echo off
setlocal
title CO-PO Mapper
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem  CO-PO Mapper for Windows: double-click this file.
rem  First run: creates a private Python environment in .venv and installs the
rem  app (about 2 to 3 minutes, needs internet). Later runs start in seconds.
rem  Your files stay on this computer.
rem ---------------------------------------------------------------------------

set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY goto nopython

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo  First run: setting up the CO-PO Mapper. This takes 2 to 3 minutes and needs internet.
    echo.
    %PY% -m venv .venv || goto fail
    ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
    ".venv\Scripts\python.exe" -m pip install -r capstones\copo_mapper\requirements.txt || goto fail
)

echo.
echo  Starting the CO-PO Mapper. It opens in your browser at http://localhost:8501
echo  Keep this window open while you work; close it to stop the app.
echo.
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
cd capstones\copo_mapper
"..\..\.venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
goto end

:nopython
echo.
echo  Python is not installed on this computer.
echo  1. The Python download page will open now. Click "Download Python 3" and run the installer.
echo  2. On the first screen of the installer, tick "Add python.exe to PATH", then click "Install Now".
echo  3. When it finishes, double-click run_mapper.bat again.
echo.
echo  No installation possible? Use the web version instead (see README): it runs in the browser.
start "" https://www.python.org/downloads/windows/
pause
exit /b 1

:fail
echo.
echo  Setup did not finish. Check the internet connection and run this file again.
echo  If it keeps failing, delete the .venv folder next to this file and try once more.
pause
exit /b 1

:end
endlocal
