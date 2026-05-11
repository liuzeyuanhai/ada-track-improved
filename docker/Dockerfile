ARG PYTORCH="1.10.0"
ARG CUDA="11.3"
ARG CUDNN="8"
FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

# need this for apt to not get stuck prompting the user for locale info
ENV DEBIAN_FRONTEND=noninteractive
# CUDA架构列表：支持多种GPU架构
# 6.0: Pascal (GTX 10系列)
# 6.1: Pascal (GTX 10系列)
# 7.0: Volta (V100) / Turing (RTX 20系列)
# 7.5: Turing (RTX 20系列)
# 8.0: Ampere (A100)
# 8.6: Ampere (RTX 30系列，包括RTX 3080Ti)
# 8.7: Ampere (RTX 3090等)
# 8.9: Ada Lovelace (RTX 40系列)
# +PTX: 为未来架构提供PTX兼容性
ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"
ENV FORCE_CUDA="1"
ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"
ENV CMAKE_PREFIX_PATH="$(dirname $(which conda))/../"

# 配置APT使用阿里云镜像源（国内镜像，加速下载）
RUN sed -i 's|http://archive.ubuntu.com|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/*.list 2>/dev/null || true && \
    sed -i 's|http://security.ubuntu.com|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/*.list 2>/dev/null || true

# fix for non signed nvidia pub keys (taken from https://jdhao.github.io/2022/05/05/nvidia-apt-repo-public-key-error-fix/)
RUN rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list
RUN apt-key del 7fa2af80 2>/dev/null || true
# 使用镜像站获取NVIDIA密钥（如果原地址不可用，可以使用镜像）
RUN apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/3bf863cc.pub || \
    apt-key adv --fetch-keys https://mirrors.tuna.tsinghua.edu.cn/nvidia-repos/cuda/repos/ubuntu1804/x86_64/3bf863cc.pub || true
RUN apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/machine-learning/repos/ubuntu1804/x86_64/7fa2af80.pub || \
    apt-key adv --fetch-keys https://mirrors.tuna.tsinghua.edu.cn/nvidia-repos/machine-learning/repos/ubuntu1804/x86_64/7fa2af80.pub || true

# install some useful libs
RUN apt-get update && apt-get install -y wget ffmpeg libsm6 libxext6 git ninja-build libglib2.0-0 libsm6 libxrender-dev libxext6 git nano sudo python3.8-dev build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/root/.local/bin:${PATH}"

# 配置pip使用清华大学镜像源（国内镜像，加速下载）
# 创建pip配置文件以使用镜像源
RUN mkdir -p /root/.pip && \
    echo "[global]" > /root/.pip/pip.conf && \
    echo "index-url = https://pypi.tuna.tsinghua.edu.cn/simple" >> /root/.pip/pip.conf && \
    echo "trusted-host = pypi.tuna.tsinghua.edu.cn" >> /root/.pip/pip.conf

# 如果需要使用其他镜像源，可以修改上面的index-url为：
# 阿里云: https://mirrors.aliyun.com/pypi/simple/
# 中科大: https://pypi.mirrors.ustc.edu.cn/simple/
# 豆瓣: https://pypi.douban.com/simple/

RUN pip install matplotlib \
                tqdm \
                imageio \
                numba \
                pandas \
                pyyaml \
                scipy \
                seaborn \
                tensorboard \
                numpy==1.21 \
                nuscenes-devkit \
                motmetrics==1.1.3 \
                einops \
                flash-attn==0.2.2 \
                yapf==0.40.1

# 安装mmcv-full，使用OpenMMLab官方源或镜像
# 如果官方源不可用，可以尝试从GitHub releases下载或使用其他镜像
RUN pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html || \
    pip install mmcv-full==1.4.0 -f https://github.com/open-mmlab/mmcv/releases || \
    pip install mmcv-full==1.4.0

RUN pip install mmdet==2.25.3 && pip install setuptools==59.5.0
RUN pip install mmsegmentation==0.30.0
RUN pip install torch_geometric==2.0.4

# 安装PyTorch Geometric相关包，使用官方源或清华镜像
RUN pip install torch_scatter==2.0.9 torch_sparse==0.6.13 torch_cluster==1.6.0 torch_spline_conv==1.2.1 \
    -f https://data.pyg.org/whl/torch-1.10.0%2Bcu113.html || \
    pip install torch_scatter==2.0.9 torch_sparse==0.6.13 torch_cluster==1.6.0 torch_spline_conv==1.2.1 \
    -f https://mirrors.tuna.tsinghua.edu.cn/pytorch/whl/torch_stable.html || \
    pip install torch_scatter==2.0.9 torch_sparse==0.6.13 torch_cluster==1.6.0 torch_spline_conv==1.2.1

WORKDIR /workspace