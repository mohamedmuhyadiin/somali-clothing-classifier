@echo off
title Aqoonsiga Dharka Soomaaliyeed
cd /d "%~dp0"
if exist "C:\ProgramData\anaconda3\Scripts\activate.bat" call "C:\ProgramData\anaconda3\Scripts\activate.bat"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
echo App-ka ayaa furmaya. Daaqaddan ha xirin inta aad isticmaalayso.
start "" /min cmd /c "timeout /t 8 >nul & start http://localhost:8507"
python -m streamlit run app.py --server.port 8507 --server.headless true --browser.gatherUsageStats false
echo.
echo App-ku wuu istaagay. Haddii khalad kor ku qoran yahay, sawir ka qaad.
pause
