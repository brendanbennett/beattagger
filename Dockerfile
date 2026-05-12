FROM nvcr.io/nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install Python 3.11 from the deadsnakes PPA (Ubuntu 22.04 ships 3.10)
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        ca-certificates \
        curl \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3.11-venv \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && apt-get purge -y software-properties-common \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Tools needed at build time and (optionally) runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch 2.6 built against CUDA 12.6
RUN pip install --no-cache-dir \
        torch==2.6.0 \
        torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu126

RUN pip install natten==0.17.5+torch260cu126 -f https://whl.natten.org

# Install madmom deps
RUN pip install --no-cache-dir \
        cython \
        scipy \
        mido

RUN pip install --no-cache-dir \
        "git+https://github.com/brendanbennett/madmom.git@f4aa6197a23b275ea33b1fe4e060aa73498416bd" \
        "git+https://github.com/brendanbennett/all-in-one.git@6783312506e77cf7637258e260fd5e13e7ce9e15" \
        mutagen \
        watchdog

RUN groupadd -g 1000 appuser && useradd -u 1000 -g 1000 -m appuser && chown -R appuser:appuser /app

COPY allinone.py watcher.py /app/

ENV INPUT_DIR=/data/download \
    OUTPUT_DIR=/data/tagged \
    STABLE_SECS=5

USER appuser

CMD ["python", "/app/watcher.py"]