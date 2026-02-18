FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# System dependencies
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-venv \
    git wget \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip setuptools wheel

# ---------------------------------------------------------------------------
# Install PyTorch + diffusers (with Z-Image support)
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision

# Z-Image requires latest diffusers from source
RUN pip install --no-cache-dir \
    git+https://github.com/huggingface/diffusers \
    transformers \
    accelerate \
    sentencepiece \
    protobuf

# ---------------------------------------------------------------------------
# Install RunPod SDK
# ---------------------------------------------------------------------------
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# ---------------------------------------------------------------------------
# Copy handler
# ---------------------------------------------------------------------------
COPY handler.py /app/handler.py

CMD ["python", "/app/handler.py"]
