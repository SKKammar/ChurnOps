Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn src.app.api:app --host 127.0.0.0 --port 8000" -NoNewWindow
Start-Sleep -Seconds 3
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m streamlit run src/app/streamlit.py --server.port 8501" -NoNewWindow
