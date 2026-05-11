# ADA-Track Docker 容器运行脚本
# 自动使用当前项目路径

Write-Host "准备运行 ADA-Track Docker 容器..." -ForegroundColor Green
Write-Host ""

# 获取当前项目路径
$projectPath = (Get-Location).Path
$workDirsPath = Join-Path $projectPath "work_dirs"

Write-Host "项目路径: $projectPath" -ForegroundColor Cyan
Write-Host "工作目录: $workDirsPath" -ForegroundColor Cyan
Write-Host ""

# 检查容器是否已存在
$existingContainer = docker ps -a --filter "name=ada_track" --format "{{.Names}}"
if ($existingContainer) {
    Write-Host "检测到已存在的容器: ada_track" -ForegroundColor Yellow
    $response = Read-Host "是否删除并重新创建? (y/n)"
    if ($response -eq "y" -or $response -eq "Y") {
        Write-Host "删除旧容器..." -ForegroundColor Yellow
        docker rm -f ada_track 2>$null
        Write-Host "已删除" -ForegroundColor Green
    } else {
        Write-Host "使用现有容器..." -ForegroundColor Cyan
        docker start ada_track
        docker exec -it ada_track bash
        exit
    }
}

# 检查是否有数据目录需要挂载
Write-Host ""
$mountData = Read-Host "是否需要挂载数据目录? (y/n，如果不需要直接回车)"
$dataMount = ""
if ($mountData -eq "y" -or $mountData -eq "Y") {
    $dataPath = Read-Host "请输入数据目录路径 (例如: D:\BaiduNetdiskDownload)"
    if ($dataPath -and (Test-Path $dataPath)) {
        $dataMount = "--mount type=bind,source=`"$dataPath`",target=/workspace/data,consistency=cached "
        Write-Host "将挂载数据目录: $dataPath" -ForegroundColor Green
    } else {
        Write-Host "路径不存在，将跳过数据目录挂载" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "正在启动容器..." -ForegroundColor Green
Write-Host ""

# 构建 docker run 命令
$dockerCmd = "docker run --gpus all --shm-size=16g " +
             "--mount type=bind,source=`"$projectPath`",target=/workspace,consistency=cached " +
             "--mount type=bind,source=`"$workDirsPath`",target=/workspace/work_dirs,consistency=cached " +
             $dataMount +
             "--name ada_track -it ada_track:v2.0"

# 显示命令（用于调试）
Write-Host "执行命令:" -ForegroundColor Gray
Write-Host $dockerCmd -ForegroundColor DarkGray
Write-Host ""

# 运行容器
Invoke-Expression $dockerCmd
















