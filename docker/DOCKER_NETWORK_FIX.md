# Docker 网络连接问题解决方案

## 问题：DNS 解析失败 (no such host)

这是网络连接或DNS解析问题。以下是几个解决方案：

## 解决方案

### 方案1：修改 Docker Desktop DNS 配置

1. **打开 Docker Desktop 设置**
2. **选择 "Docker Engine"**
3. **在 JSON 配置中添加 DNS 配置**：

```json
{
  "builder": {
    "gc": {
      "defaultKeepStorage": "20GB",
      "enabled": true
    }
  },
  "experimental": false,
  "dns": [
    "8.8.8.8",
    "8.8.4.4",
    "114.114.114.114",
    "223.5.5.5"
  ],
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://dockerproxy.com",
    "https://mirror.baidubce.com"
  ]
}
```

4. **点击 "Apply & Restart"**

### 方案2：使用可用的镜像源

尝试这些镜像源（更新你的 Docker Engine 配置）：

```json
{
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://dockerproxy.com",
    "https://mirror.baidubce.com",
    "https://docker.nju.edu.cn"
  ]
}
```

### 方案3：直接从其他源拉取镜像

如果镜像源都不可用，可以尝试：

```powershell
# 方法1：使用代理拉取
docker pull pytorch/pytorch:1.10.0-cuda11.3-cudnn8-devel

# 方法2：如果网络允许，直接使用官方源（可能需要VPN）
# 临时禁用镜像源，直接连接官方源
```

### 方案4：使用代理

如果你有可用的代理：

1. **Docker Desktop 设置** → **Resources** → **Proxies**
2. 配置代理：
   - Manual proxy configuration
   - HTTP proxy: `http://你的代理地址:端口`
   - HTTPS proxy: `http://你的代理地址:端口`

### 方案5：检查网络和防火墙

1. **检查网络连接**：确保能正常访问互联网
2. **检查防火墙**：确保 Windows 防火墙没有阻止 Docker
3. **检查 VPN**：如果使用 VPN，尝试切换节点或暂时关闭 VPN

## 快速诊断命令

```powershell
# 检查 Docker 是否能解析DNS
docker run --rm busybox nslookup docker.mirrors.ustc.edu.cn

# 检查网络连接
docker run --rm busybox ping -c 3 8.8.8.8
```

## 如果所有方法都失败

可以考虑：
1. **使用 VPN**：连接稳定的 VPN 后再尝试
2. **使用公司的网络**：如果是在公司网络，可能有防火墙限制
3. **联系网络管理员**：检查是否有网络策略限制 Docker 访问


