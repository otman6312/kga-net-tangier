@echo off
REM Tangier KGA-Net project: rebuilds all results, benchmarks and figures, then makes
REM kga_results_for_claude.zip. Double-click this file.
REM The data file Tanger_Master_Dataset_Final.txt must be in this same folder.
chcp 65001 >nul
cd /d "%~dp0"
if not exist "Tanger_Master_Dataset_Final.txt" if not exist "Tanger_Master_Dataset_Cleaned_2008_2025.txt" (
  echo.
  echo The data file is missing.
  echo Put Tanger_Master_Dataset_Final.txt in this folder: %~dp0
  echo.
  pause
  exit /b 1
)
set PY=python
where py >nul 2>nul && set PY=py
%PY% -m pip install --quiet numpy pandas scipy statsmodels matplotlib
%PY% "%~dp0kga_net.py" --all
