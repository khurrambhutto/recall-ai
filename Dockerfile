# Use a lightweight standard Python base image
FROM python:3.12-slim

# Install uv for fast dependency management and curl for healthcheck
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir uv

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=8008

# Set working directory
WORKDIR /app

# Copy and install dependencies from requirements.txt (cached layer)
COPY requirements.txt ./
RUN uv pip install --system -r requirements.txt

# Pre-download and cache Hugging Face models so they are baked into the image
# This makes container startup near-instant and offline-ready at runtime
RUN python -c "from transformers import T5Tokenizer, T5ForConditionalGeneration, BertTokenizer, BertModel; \
T5Tokenizer.from_pretrained('t5-small'); \
T5ForConditionalGeneration.from_pretrained('t5-small'); \
BertTokenizer.from_pretrained('bert-base-uncased'); \
BertModel.from_pretrained('bert-base-uncased')"

# Copy application files
COPY app.py ./
COPY static/ ./static/

# Expose app port
EXPOSE 8008

# Healthcheck to verify the app is responding
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8008/ || exit 1

# Run application
CMD ["python", "app.py"]
