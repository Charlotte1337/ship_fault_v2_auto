#!/bin/bash
set -e

mkdir -p /app/models
mkdir -p /app/models/bge-small-zh-v1.5

if [ -n "$AURA_HOST" ]; then
  echo "Starting Neo4j tunnel..."
  socat TCP-LISTEN:7687,fork,reuseaddr OPENSSL:${AURA_HOST}:${AURA_PORT:-7687},verify=0 &
fi

if [ ! -f "/app/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" ]; then
  if [ -n "$MODEL_URL" ]; then
    echo "Downloading GGUF model..."
    curl -L "$MODEL_URL" -o /app/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
  else
    echo "MODEL_URL is not set and GGUF model is missing."
    exit 1
  fi
fi

if [ ! -f "/app/models/bge-small-zh-v1.5/config.json" ]; then
  if [ -n "$EMBEDDING_ZIP_URL" ]; then
    echo "Downloading embedding model zip..."
    curl -L "$EMBEDDING_ZIP_URL" -o /tmp/bge-small-zh-v1.5.zip
    unzip -o /tmp/bge-small-zh-v1.5.zip -d /tmp/bge_extract >/dev/null
    if [ -d "/tmp/bge_extract/bge-small-zh-v1.5" ]; then
      cp -r /tmp/bge_extract/bge-small-zh-v1.5/* /app/models/bge-small-zh-v1.5/
    else
      cp -r /tmp/bge_extract/* /app/models/bge-small-zh-v1.5/
    fi
  else
    echo "EMBEDDING_ZIP_URL is not set and embedding model is missing."
    exit 1
  fi
fi

echo "Starting Streamlit..."
streamlit run app.py --server.port ${PORT:-10000} --server.address 0.0.0.0
