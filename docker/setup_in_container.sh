#!/bin/bash

set -x

# 检查 mmdetection3d 是否存在且包含 setup.py
if [ -f "/workspace/mmdetection3d/setup.py" ]; then
    echo "Installing mmdetection3d from local directory..."
    pip install -e /workspace/mmdetection3d/
else
    echo "Warning: mmdetection3d/setup.py not found. Skipping local installation."
    echo "If mmdetection3d is already installed via pip, this is OK."
    echo "Otherwise, you may need to initialize git submodules:"
    echo "  git submodule update --init --recursive"
fi

# 安装当前项目
pip install -e .

# 确保 numpy 版本正确
pip install numpy==1.21.0
