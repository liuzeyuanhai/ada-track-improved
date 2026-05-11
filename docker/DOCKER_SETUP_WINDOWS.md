# Windows Docker 网络问题解决方案

## 问题：无法连接到 Docker Hub

如果遇到 `failed to resolve source metadata for docker.io` 错误，需要配置 Docker 使用国内镜像源。

## 解决方案

### 方法1：配置 Docker Desktop 使用国内镜像源（推荐）

1. **打开 Docker Desktop**
2. **点击右上角的设置图标（齿轮）**
3. **选择 "Docker Engine"**
4. **在 JSON 配置中添加以下内容**：

```json
{
  "builder": {
    "gc": {
      "defaultKeepStorage": "20GB",
      "enabled": true
    }
  },
  "experimental": false,
  "registry-mirrors": [
    "https://docker.mirrors.ustc.edu.cn",
    "https://hub-mirror.c.163.com",
    "https://mirror.baidubce.com"
  ]
}
```

5. **点击 "Apply & Restart"** 应用并重启 Docker

### 方法2：使用代理

如果你有可用的代理，可以在 Docker Desktop 设置中配置：

1. 打开 Docker Desktop 设置
2. 选择 "Resources" -> "Proxies"
3. 配置你的代理设置

### 方法3：使用其他基础镜像源

如果上述方法都不行，可以尝试使用其他镜像源的基础镜像。

## 配置完成后重新构建

```powershell
docker build -t ada_track:v2.0 -f docker/Dockerfile .
```

## 其他可能的问题

如果仍然无法连接，可以尝试：

1. **检查网络连接**：确保能正常访问互联网
2. **检查防火墙**：确保防火墙没有阻止 Docker
3. **使用 VPN**：如果在中国大陆，可能需要使用 VPN
4. **等待重试**：有时候是 Docker Hub 临时故障，可以稍后重试


