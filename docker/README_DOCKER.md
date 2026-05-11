# Docker 使用指南

## Windows 上的 Docker 使用步骤

### 1. 构建 Docker 镜像

在项目根目录（`ADA-Track-ada_track_pp`）下运行：

```bash
docker build -t ada_track:v2.0 -f docker/Dockerfile .
```

或者从 `docker` 文件夹内构建（需要指定 Dockerfile 路径）：

```bash
cd docker
docker build -t ada_track:v2.0 -f Dockerfile ..
```

**注意**：构建过程可能需要较长时间，因为需要下载和安装所有依赖。

### 2. 运行 Docker 容器

#### 方式一：使用 run.sh 脚本（Linux/Mac）

如果你的系统支持 bash，可以修改 `docker/run.sh` 中的路径，然后运行：

```bash
bash docker/run.sh <数据目录> <项目目录> <实验输出目录>
```

#### 方式二：直接使用 docker run 命令（推荐 Windows）

在项目根目录运行：

```powershell
docker run --gpus all --shm-size=16g `
  --mount type=bind,source="D:\BaiduNetdiskDownload",target=/workspace/data,consistency=cached `
  --mount type=bind,source="D:\1.git file\git school  job\py-----camera\ADA-Track-ada_track_pp\ADA-Track-ada_track_pp",target=/workspace,consistency=cached `
  --mount type=bind,source="D:\1.git file\git school  job\py-----camera\ADA-Track-ada_track_pp\ADA-Track-ada_track_pp\work_dirs",target=/workspace/work_dirs,consistency=cached `
  --name ada_track_drone `
  -it `
  ada_track:v2.0
```

**参数说明**：
- `--gpus all`: 使用所有可用GPU（确保安装了 nvidia-docker）
- `--shm-size=16g`: 设置共享内存大小为16GB
- `--mount`: 挂载目录到容器内
  - `source`: Windows 上的路径
  - `target`: 容器内的路径
- `--name ada_track_drone`: 容器名称
- `-it`: 交互式终端
- `ada_track:v2.0`: 镜像名称

### 3. 在容器内安装项目

进入容器后，运行安装脚本：

```bash
bash /workspace/docker/setup_in_container.sh
```

或者手动安装：

```bash
cd /workspace
pip install -e ./mmdetection3d/
pip install -e .
pip install numpy==1.21.0
```

### 4. 开始训练

在容器内运行：

```bash
cd /workspace
python tools/train_tracker.py plugin/configs/ada_track_pp_drone.py --work-dir work_dirs/ada_track_pp_drone --seed 42
```

## 注意事项

1. **GPU 支持**：确保已安装 NVIDIA Docker 支持（nvidia-container-toolkit）
2. **路径问题**：Windows 路径中有空格，需要使用引号
3. **数据挂载**：确保数据路径正确，容器内路径为 `/workspace/data/...`
4. **工作目录**：容器内的项目根目录是 `/workspace`

## 简化版命令（如果你在项目根目录）

```powershell
# 1. 构建镜像
docker build -t ada_track:v2.0 -f docker/Dockerfile .

# 2. 运行容器（请根据你的实际路径修改）
docker run --gpus all --shm-size=16g `
  -v "D:\BaiduNetdiskDownload:/workspace/data" `
  -v "${PWD}:/workspace" `
  -v "${PWD}\work_dirs:/workspace/work_dirs" `
  --name ada_track_drone -it ada_track:v2.0
```


