FROM python:3.10-slim

# Install dependency OS untuk TensorFlow, scipy, dll
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        python3-dev \
        libssl-dev \
        libffi-dev \
        curl \
        git \
        && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Upgrade pip dulu
RUN pip install --upgrade pip

# Install python packages
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ARG API_PORT
ENV API_PORT=${API_PORT}
EXPOSE ${API_PORT}

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port $API_PORT"]
