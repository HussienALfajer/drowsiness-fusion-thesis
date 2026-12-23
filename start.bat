@echo off
rem Starts DrowsyFusion and opens it in the browser. Close this window to stop it.
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Die Python-Umgebung fehlt. Bitte zuerst die Einrichtung aus README.md ausfuehren.
  echo The Python environment is missing. Please run the setup in README.md first.
  pause
  exit /b 1
)
if not exist "frontend\dist\index.html" (
  echo Die Oberflaeche ist noch nicht gebaut: npm --prefix frontend ci, dann npm --prefix frontend run build
  echo The interface has not been built: npm --prefix frontend ci, then npm --prefix frontend run build
  pause
  exit /b 1
)
rem Open the page only once the server answers.
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){try{$null=Invoke-WebRequest http://localhost:8765/ -UseBasicParsing -TimeoutSec 2;Start-Process http://localhost:8765;break}catch{Start-Sleep 1}}"
".venv\Scripts\python.exe" -m drowsyfusion serve %*
if errorlevel 1 pause
