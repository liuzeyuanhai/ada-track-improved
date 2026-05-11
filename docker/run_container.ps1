# Docker 容器运行脚本 (PowerShell)
# 使用前请确认路径是否正确

# 停止并删除已存在的容器（如果存在）
docker stop ada_track_drone 2>$null
docker rm ada_track_drone 2>$null

# 运行容器
docker run --gpus all --shm-size=16g `
  --mount type=bind,source="D:\BaiduNetdiskDownload",target=/workspace/data,consistency=cached `
  --mount type=bind,source="D:\ADA-Track-ada_track_pp\ADA-Track-ada_track_pp",target=/workspace,consistency=cached `
  --mount type=bind,source="D:\ADA-Track-ada_track_pp\ADA-Track-ada_track_pp\work_dirs",target=/workspace/work_dirs,consistency=cached `
  --name ada_track_drone `
  -it `
  ada_track:v2.0

