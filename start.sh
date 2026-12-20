#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v docker >/dev/null 2>&1; then
  echo "未检测到 Docker，请先安装 Docker Engine。"
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "未检测到 Docker Compose v2，请先安装 docker-compose-plugin。"
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "当前用户无法访问 Docker，请使用 sudo ./start.sh 或把用户加入 docker 组。"
  exit 1
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo "未发现 .env，已根据 .env.example 创建；默认以本地演示模式启动。"
fi

HTTP_PORT_VALUE="$(
  awk -F= '
    /^[[:space:]]*HTTP_PORT[[:space:]]*=/ {
      value=$2
      gsub(/[[:space:]"'\''\r]/, "", value)
      result=value
    }
    END { print result }
  ' .env
)"
HTTP_PORT_VALUE="${HTTP_PORT_VALUE:-80}"

echo "开始构建并启动 MyAgentMind..."
docker compose up -d --build

echo "等待服务健康检查..."
ready=0
for _ in $(seq 1 60); do
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS "http://127.0.0.1:${HTTP_PORT_VALUE}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
  elif command -v wget >/dev/null 2>&1; then
    if wget -qO- "http://127.0.0.1:${HTTP_PORT_VALUE}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
  else
    if docker compose ps --status running --services | grep -qx server; then
      ready=1
      break
    fi
  fi
  sleep 2
done

docker compose ps

if [ "$ready" -ne 1 ]; then
  echo "服务未在预期时间内通过健康检查，最近日志："
  docker compose logs --tail=80 server frontend
  exit 1
fi

if [ "$HTTP_PORT_VALUE" = "80" ]; then
  echo "MyAgentMind 已启动：http://服务器IP"
else
  echo "MyAgentMind 已启动：http://服务器IP:${HTTP_PORT_VALUE}"
fi
