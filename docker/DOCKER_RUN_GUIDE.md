# Docker 容器运行指南

## 镜像已构建完成！接下来的步骤：

### 步骤 1：运行 Docker 容器

在 PowerShell 中（项目根目录），运行以下命令：

```powershell
docker run --gpus all --shm-size=16g `
  --mount type=bind,source="D:\BaiduNetdiskDownload",target=/workspace/data,consistency=cached `
  --mount type=bind,source="D:\1.git file\git school  job\py-----camera\ADA-Track-ada_track_pp\ADA-Track-ada_track_pp",target=/workspace,consistency=cached `
  --mount type=bind,source="D:\1.git file\git school  job\py-----camera\ADA-Track-ada_track_pp\ADA-Track-ada_track_pp\work_dirs",target=/workspace/work_dirs,consistency=cached `
  --name ada_track_drone `
  -it `
  ada_track:v2.0
```

**注意**：
- 如果容器名称 `ada_track_drone` 已存在，先删除：`docker rm -f ada_track_drone`
- 确保已安装 NVIDIA Docker 支持（Docker Desktop 会自动检测）

### 步骤 2：在容器内安装项目依赖

进入容器后，你会看到类似 `root@xxxxx:/workspace#` 的提示符。

运行安装脚本：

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

**这个过程可能需要 5-10 分钟**，请耐心等待。

### 步骤 3：验证安装

安装完成后，可以验证一下：

```bash
cd /workspace
python -c "import mmdet3d; print('mmdet3d installed successfully')"
```

### 步骤 4：开始训练

在容器内运行训练命令：

```bash
cd /workspace
python tools/train_tracker.py plugin/configs/ada_track_pp_drone.py --work-dir work_dirs/ada_track_pp_drone --seed 42
```

## 常用 Docker 命令

### 查看运行的容器
```powershell
docker ps
```

### 查看所有容器（包括已停止的）
```powershell
docker ps -a
```

### 重新进入已停止的容器
```powershell
docker start ada_track_drone
docker exec -it ada_track_drone bash
```

### 停止容器
```powershell
docker stop ada_track_drone
```

### 删除容器
```powershell
docker rm -f ada_track_drone
```

## 注意事项

1. **GPU 支持**：如果 `--gpus all` 报错，可能需要安装 nvidia-container-toolkit（Windows Docker Desktop 通常自动支持）

2. **路径挂载**：
   - 容器内的数据路径：`/workspace/data/JPEGImages/trainuav` 和 `/workspace/data/JPEGImages/valuav`
   - 项目路径：`/workspace`
   - 输出路径：`/workspace/work_dirs`

3. **配置文件路径**：容器内的配置文件路径需要检查一下，确保数据路径正确

4. **退出容器**：使用 `exit` 命令退出容器（容器会停止）

5. **后台运行**：如果需要后台运行，可以使用 `docker exec` 进入正在运行的容器

