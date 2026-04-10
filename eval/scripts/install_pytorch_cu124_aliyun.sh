#!/usr/bin/env bash
# PyTorch CUDA 12.4：官方 cu124 索引提供 torch/torchvision 轮子；
# 依赖（nvidia-*、sympy 等）走阿里云 PyPI 镜像，加速国内下载。
set -euo pipefail
ALIYUN_PYPI="${ALIYUN_PYPI:-https://mirrors.aliyun.com/pypi/simple/}"
PYTORCH_CU124="${PYTORCH_CU124:-https://download.pytorch.org/whl/cu124}"
TORCH_VER="${TORCH_VER:-2.6.0+cu124}"
TV_VER="${TV_VER:-0.21.0+cu124}"

exec pip3 install --no-cache-dir \
  "torch==${TORCH_VER}" "torchvision==${TV_VER}" \
  --index-url "${PYTORCH_CU124}" \
  --extra-index-url "${ALIYUN_PYPI}" \
  --trusted-host mirrors.aliyun.com
