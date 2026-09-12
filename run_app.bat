@echo off
REM Double-click launcher: activates the myenv conda environment and
REM starts the combined Screening Suite app in your default browser.
REM Requires GEMINI_API_KEY to already be set as a user environment
REM variable (see README.md).

call "%USERPROFILE%\miniconda3\Scripts\activate.bat" myenv
cd /d "%~dp0"
streamlit run app_screening_suite.py
pause
