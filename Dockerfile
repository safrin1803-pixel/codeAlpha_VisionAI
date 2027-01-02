FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# System dependencies required by OpenCV & Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch first, then remaining backend dependencies
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r backend/requirements.txt

# Copy backend, custom trained model, and training config
COPY backend/ ./backend/
COPY models/ ./models/
COPY training/ ./training/

RUN mkdir -p outputs/processed_videos outputs/screenshots outputs/reports outputs/uploads outputs/evaluations outputs/training_runs datasets && \
    chmod -R 777 /app

EXPOSE 7860

CMD ["python", "backend/app.py"]
