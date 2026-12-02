FROM python:3.12-slim

# Системные зависимости для torchaudio, soundfile, matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Кэш Hugging Face внутри контейнера
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
ENV HF_HUB_CACHE=/app/.cache/huggingface/hub

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Скачиваем модели в кэш при сборке (чтобы не качать при запуске)
RUN python -c "from transformers import AutoTokenizer, AutoModel; \
    AutoTokenizer.from_pretrained('distilbert-base-uncased'); \
    AutoModel.from_pretrained('distilbert-base-uncased')"

COPY model.py data.py train.py inference.py prepare_data.py ./

CMD ["python", "train.py"]