FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY frontend ./frontend
COPY models ./models
COPY data/advice ./data/advice
COPY training/config.yaml ./training/config.yaml
EXPOSE 7860
CMD ["uvicorn","backend.app:app","--host","0.0.0.0","--port","7860"]
