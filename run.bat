@echo off
echo ========================================================
echo ChurnOps Enterprise Retention Engine - Startup Script
echo ========================================================
echo.

echo [1/2] Starting FastAPI Backend Service...
start /b .\.venv\Scripts\python.exe -m uvicorn src.app.api:app --host 0.0.0.0 --port 8000

echo [2/2] Starting Streamlit Dashboard...
timeout /t 3 /nobreak > nul
start /b .\.venv\Scripts\python.exe -m streamlit run src/app/streamlit.py --server.port 8501

echo.
echo All services have been started in the background.
echo You can access the dashboard at: http://localhost:8501
echo You can access the API docs at: http://127.0.0.1:8000/docs
echo.
echo Note: Closing this window will not stop the background services.
pause
