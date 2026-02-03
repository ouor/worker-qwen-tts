# base image with cuda 12.6
FROM nvidia/cuda:12.6.1-cudnn-runtime-ubuntu22.04

# install python 3.10 and system dependencies
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    git \
    ffmpeg \
    sox \
    libsox-fmt-all \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# set python3.10 as the default python
RUN ln -sf /usr/bin/python3.10 /usr/local/bin/python && \
    ln -sf /usr/bin/python3.10 /usr/local/bin/python3

# install uv for faster pip installs
RUN pip install uv

# create venv
ENV PATH="/.venv/bin:${PATH}"
RUN uv venv --python 3.10 /.venv

# Install heavy dependencies first for better caching
RUN uv pip install \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    torch==2.8.0+cu126 \
    torchaudio==2.8.0+cu126 \
    torchvision \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# install remaining dependencies
COPY requirements.txt /requirements.txt
RUN uv pip install -r /requirements.txt

# copy application files
COPY download_weights.py schemas.py handler.py /

# download the weights from hugging face during build
# Using HF_HUB_ENABLE_HF_TRANSFER for faster downloads
ENV HF_HUB_ENABLE_HF_TRANSFER=1
RUN python /download_weights.py

# run the handler
CMD ["python", "-u", "/handler.py"]
