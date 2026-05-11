# 检查已有的 PyTorch 镜像脚本
# 用于查找可以复用的 Docker 镜像

Write-Host "正在检查本地已有的 PyTorch 相关镜像..." -ForegroundColor Green
Write-Host ""

# 查找所有包含 pytorch 的镜像
$pytorchImages = docker images | Select-String -Pattern "pytorch"

if ($pytorchImages) {
    Write-Host "找到以下 PyTorch 镜像：" -ForegroundColor Yellow
    docker images | Select-String -Pattern "pytorch"
    Write-Host ""
    
    Write-Host "建议：" -ForegroundColor Cyan
    Write-Host "1. 如果已有 pytorch/pytorch:1.10.0-cuda11.3-cudnn8-devel，Docker 会自动使用缓存，不会重复下载" -ForegroundColor White
    Write-Host "2. 如果想使用其他版本的 PyTorch 镜像作为基础，可以使用 Dockerfile.custom：" -ForegroundColor White
    Write-Host "   docker build -t ada_track:v2.0 -f docker/Dockerfile.custom --build-arg BASE_IMAGE=你的镜像名:标签 ." -ForegroundColor Gray
    Write-Host ""
    Write-Host "3. 查看镜像详细信息：" -ForegroundColor White
    Write-Host "   docker inspect 镜像名:标签" -ForegroundColor Gray
} else {
    Write-Host "未找到 PyTorch 镜像" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Docker 会自动缓存基础镜像层，如果之前构建过类似项目，" -ForegroundColor Cyan
    Write-Host "Docker 会复用已下载的基础镜像层，不会重复下载。" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "查看所有镜像：" -ForegroundColor Green
Write-Host "docker images" -ForegroundColor Gray



















