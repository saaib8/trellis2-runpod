# syntax=docker/dockerfile:1
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda-12.4
ENV PATH=${CUDA_HOME}/bin:/opt/conda/envs/trellis2/bin:/opt/conda/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV OPENCV_IO_ENABLE_OPENEXR=1
ENV HF_HOME=/weights/hf_cache
ENV TRANSFORMERS_CACHE=/weights/hf_cache
# Target A40 (SM86, Ampere). Required when no GPU is visible at build time.
ENV TORCH_CUDA_ARCH_LIST="8.6"
ENV ATTN_BACKEND=flash_attn

RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs wget curl \
        build-essential ninja-build \
        libgl1-mesa-glx libglib2.0-0 \
        libjpeg-dev libpng-dev \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
        -O /tmp/miniforge.sh && \
    bash /tmp/miniforge.sh -b -p /opt/conda && \
    rm /tmp/miniforge.sh && \
    /opt/conda/bin/conda clean -afy

RUN /opt/conda/bin/conda create -n trellis2 python=3.10 pip -y && \
    /opt/conda/bin/conda clean -afy

# Use explicit pip path to guarantee trellis2 env (not base Python 3.13)
ENV PIP=/opt/conda/envs/trellis2/bin/pip
ENV PYTHON=/opt/conda/envs/trellis2/bin/python

RUN $PIP install --no-cache-dir \
    torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

RUN $PIP install --no-cache-dir \
    imageio imageio-ffmpeg \
    tqdm easydict \
    opencv-python-headless \
    ninja \
    trimesh \
    transformers==4.56.0 \
    psutil \
    tensorboard pandas lpips zstandard \
    kornia timm \
    huggingface_hub \
    runpod

RUN $PIP install --no-cache-dir \
    git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

RUN $PIP install --no-cache-dir flash-attn==2.7.3 --no-build-isolation

WORKDIR /app
COPY . /app

RUN git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/ext/nvdiffrast && \
    $PIP install --no-cache-dir /tmp/ext/nvdiffrast --no-build-isolation

RUN git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/ext/nvdiffrec && \
    $PIP install --no-cache-dir /tmp/ext/nvdiffrec --no-build-isolation

RUN git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/ext/CuMesh && \
    $PIP install --no-cache-dir /tmp/ext/CuMesh --no-build-isolation

RUN git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/ext/FlexGEMM && \
    $PIP install --no-cache-dir /tmp/ext/FlexGEMM --no-build-isolation

RUN cp -r /app/o-voxel /tmp/ext/o-voxel && \
    $PIP install --no-cache-dir /tmp/ext/o-voxel --no-build-isolation

RUN --mount=type=secret,id=hf_token $PYTHON -c "\
from huggingface_hub import snapshot_download; \
token = open('/run/secrets/hf_token').read().strip() if __import__('os').path.exists('/run/secrets/hf_token') else None; \
snapshot_download( \
    'microsoft/TRELLIS.2-4B', \
    local_dir='/weights/TRELLIS.2-4B', \
    token=token, \
    ignore_patterns=['*.md', '*.txt'] \
)"

RUN --mount=type=secret,id=hf_token $PYTHON -c "\
from transformers import AutoModelForImageSegmentation; \
import os; token = open('/run/secrets/hf_token').read().strip() if os.path.exists('/run/secrets/hf_token') else None; \
AutoModelForImageSegmentation.from_pretrained( \
    'ZhengPeng7/BiRefNet', \
    trust_remote_code=True, \
    token=token, \
    cache_dir='/weights/hf_cache' \
)"

ENV WEIGHTS_PATH=/weights/TRELLIS.2-4B
ENV PYTHONPATH=/app

CMD ["/opt/conda/envs/trellis2/bin/python", "-u", "/app/deployment/handler_runpod.py"]

