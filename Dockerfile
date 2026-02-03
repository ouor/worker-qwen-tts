# base image with cuda 12.1 and python 3.11
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# install python 3.11 and system dependencies
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# set python3.11 as the default python
RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python && \
    ln -sf /usr/bin/python3.11 /usr/local/bin/python3

# install uv for faster pip installs
RUN pip install uv

# create venv
ENV PATH="/.venv/bin:${PATH}"
RUN uv venv --python 3.11 /.venv

# install torch with cuda 12.1 support
RUN uv pip install torch torchaudio --extra-index-url https://download.pytorch.org/whl/cu121

# install flash-attn (using pre-built wheel to save time)
RUN uv pip install flash-attn --no-build-isolation

# install remaining dependencies
COPY requirements.txt /requirements.txt
RUN uv pip install -r /requirements.txt

# copy application files
COPY download_weights.py schemas.py handler.py /

# download the weights from hugging face during build
RUN python /download_weights.py

# run the handler
CMD ["python", "-u", "/handler.py"]
