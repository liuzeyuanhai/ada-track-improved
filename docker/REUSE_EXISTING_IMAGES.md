# 复用已有 PyTorch 镜像指南

## 为什么可以复用？

Docker 使用**层缓存机制**，如果你之前已经下载或构建过相同的基础镜像，Docker 会直接使用缓存，不会重复下载。

## 方案 1：使用 Docker 自动缓存（推荐）

**最简单的方式**：直接使用原 Dockerfile，Docker 会自动检测并复用已有的基础镜像层。

```powershell
# 直接构建，Docker 会自动使用缓存
docker build -t ada_track:v2.0 -f docker/Dockerfile .
```

**工作原理**：
- 如果本地已有 `pytorch/pytorch:1.10.0-cuda11.3-cudnn8-devel` 镜像，Docker 会直接使用
- 如果本地有其他 PyTorch 镜像的部分层，也会尽量复用
- 只有不同的层才会重新下载/构建

**检查缓存使用情况**：
```powershell
# 构建时添加 --progress=plain 可以看到哪些层使用了缓存
docker build -t ada_track:v2.0 -f docker/Dockerfile . --progress=plain
```

## 方案 2：使用已有的其他 PyTorch 镜像作为基础

如果你有其他项目的 PyTorch 镜像（比如 `my_pytorch:1.9.0`），可以修改 Dockerfile 使用它作为基础镜像。

### 方法 A：使用 Dockerfile.custom

```powershell
# 使用你已有的镜像作为基础
docker build -t ada_track:v2.0 -f docker/Dockerfile.custom --build-arg BASE_IMAGE=你的镜像名:标签 .
```

**示例**：
```powershell
# 如果你有一个名为 my_pytorch_env:v1 的镜像
docker build -t ada_track:v2.0 -f docker/Dockerfile.custom --build-arg BASE_IMAGE=my_pytorch_env:v1 .
```

### 方法 B：直接修改 Dockerfile

编辑 `docker/Dockerfile`，修改第一行：

```dockerfile
# 原版
FROM pytorch/pytorch:1.10.0-cuda11.3-cudnn8-devel

# 改为你的镜像
FROM 你的镜像名:标签
```

## 方案 3：从已有容器创建新镜像

如果你有一个正在运行的容器，里面已经安装了 PyTorch 和其他依赖：

```powershell
# 1. 查看运行中的容器
docker ps

# 2. 从容器创建新镜像
docker commit 容器ID 新镜像名:标签

# 3. 使用新镜像作为基础镜像
docker build -t ada_track:v2.0 -f docker/Dockerfile.custom --build-arg BASE_IMAGE=新镜像名:标签 .
```

## 检查已有的镜像

运行检查脚本：

```powershell
powershell -ExecutionPolicy Bypass -File docker/check_existing_images.ps1
```

或者手动查看：

```powershell
# 查看所有 PyTorch 相关镜像
docker images | findstr pytorch

# 查看所有镜像
docker images

# 查看镜像详细信息
docker inspect 镜像名:标签
```

## 版本兼容性说明

**项目要求**：
- PyTorch: 1.10.0
- CUDA: 11.3
- CUDNN: 8

**兼容性**：
- ✅ **完全匹配**：如果已有相同版本的基础镜像，直接使用
- ⚠️ **版本接近**：如果版本接近（如 PyTorch 1.9.0 + CUDA 11.1），可能可以工作，但建议测试
- ❌ **版本差异大**：如果版本差异很大，可能不兼容

**建议**：
- 优先使用方案 1（Docker 自动缓存）
- 如果必须使用其他版本，先测试是否兼容

## 节省空间的技巧

### 1. 使用多阶段构建（如果需要）

如果只想复用 PyTorch 层，可以创建多阶段构建：

```dockerfile
# 阶段1：基础 PyTorch 环境（复用已有镜像）
FROM 你的pytorch镜像:标签 AS base

# 阶段2：添加项目特定依赖
FROM base
# ... 其他安装步骤
```

### 2. 清理未使用的镜像

```powershell
# 查看镜像占用空间
docker system df

# 清理未使用的镜像（谨慎使用）
docker image prune -a
```

## 常见问题

### Q: Docker 还是会下载基础镜像？
A: 检查镜像标签是否完全匹配。Docker 是基于完整镜像名+标签来匹配的。

### Q: 可以使用不同版本的 PyTorch 吗？
A: 可以尝试，但需要测试兼容性。项目依赖特定版本的 mmcv-full，它需要匹配的 PyTorch 版本。

### Q: 如何确认使用了缓存？
A: 构建时看到 `CACHED` 标记，说明使用了缓存。

### Q: 缓存失效了怎么办？
A: 如果 Dockerfile 的前几行有变化，会导致后续层缓存失效。保持基础镜像相关行不变即可。

## 最佳实践

1. **优先使用方案 1**：让 Docker 自动管理缓存
2. **保持 Dockerfile 稳定**：基础镜像相关配置放在最前面，减少缓存失效
3. **定期清理**：定期清理不需要的镜像，但保留常用的基础镜像
4. **使用标签**：为镜像使用有意义的标签，方便管理和复用



















