FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy scikit-learn

COPY src/ ./src/

RUN mkdir -p models

CMD ["python", "src/train.py"]

