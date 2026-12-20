# 服务器部署说明

部署包不包含 `.env`、数据库、虚拟环境、`node_modules` 和 Git 历史。

## 1. 准备服务器

需要：

- Docker Engine
- Docker Compose v2
- 可访问 Docker 镜像仓库
- 对外开放 TCP 80（如后续配置 HTTPS，再开放 443）
- 建议至少 4 GB 可用内存

Ubuntu / Debian 安装 Nginx：

```bash
sudo apt update
sudo apt install -y nginx
```

## 2. 解压项目

```bash
sudo mkdir -p /opt/myagentmind
sudo unzip MyAgentMind-server.zip -d /opt/myagentmind
cd /opt/myagentmind
cp .env.example .env
```

按需编辑 `.env`，填写服务器端默认模型 Key；不填写时使用本地演示模式。

## 一键启动

```bash
chmod +x start.sh
./start.sh
```

脚本会自动完成 `.env` 初始化、镜像构建、后台启动和健康检查。需要 Docker 权限时使用：

```bash
sudo ./start.sh
```

## 方式 A：使用项目内置 Nginx，直接映射 80（推荐）

前端容器已经包含 Nginx，并反向代理 `/api` 和 `/health`。默认 `.env` 中：

```dotenv
FRONTEND_BIND=0.0.0.0
HTTP_PORT=80
```

启动：

```bash
./start.sh
```

如果服务器已安装的宿主机 Nginx 正在占用 80，请先停止它：

```bash
sudo systemctl disable --now nginx
```

然后访问：

```text
http://服务器IP
```

检查：

```bash
docker compose ps
curl -fsS http://127.0.0.1/health
```

FastAPI、QX Agent、Milvus 只监听服务器 `127.0.0.1`，不会直接暴露到公网。

## 方式 B：宿主机 Nginx 监听 80，反向代理到容器

如果希望由宿主机 Nginx 统一管理域名、HTTPS 和证书，修改 `.env`：

```dotenv
FRONTEND_BIND=127.0.0.1
HTTP_PORT=5173
```

启动项目：

```bash
./start.sh
```

安装配置：

```bash
sudo cp deploy/nginx/myagentmind.conf /etc/nginx/conf.d/myagentmind.conf
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl enable --now nginx
sudo systemctl reload nginx
```

访问：

```text
http://服务器IP
```

当前配置已关闭代理缓冲并设置 300 秒读取超时，以支持 SSE 流式回答。配置域名或 HTTPS 时，在 `deploy/nginx/myagentmind.conf` 中修改 `server_name`，再用 Certbot 或云厂商证书补充 443 配置。

## 数据与升级

业务数据保存在 Docker volume `workmind-core-data` 中，容器重建不会删除数据。

备份：

```bash
docker run --rm \
  -v workmind-core_workmind-core-data:/data \
  -v "$PWD":/backup \
  alpine sh -c 'tar czf /backup/workmind-data-$(date +%Y%m%d-%H%M%S).tar.gz -C /data .'
```

升级代码前先备份，再执行：

```bash
docker compose up -d --build
```

不要执行 `docker compose down -v`，该命令会删除持久化数据卷。
