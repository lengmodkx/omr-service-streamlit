#!/usr/bin/env bash
# 把 OMR 镜像与 compose 同步到 S02 副本并重建（在 S04 上执行，CI 调用）
#
# 背景：生产没有内网 registry，S04 构建完镜像后必须同步到 S02；
#       否则两套 OMR 代码/镜像版本不一致（历史上导致多页模板页数判断不一致、整批失败）。
# 前置：S04 上存在 /root/.ssh/id_ed25519_s02，且其公钥已加入 S02 的 authorized_keys。
# 用法（在 /opt/xm/omr-src 下）：bash deploy/deploy-s02.sh
set -euo pipefail

S02_HOST="${S02_HOST:-root@192.168.3.230}"
KEY="${S02_SSH_KEY:-/root/.ssh/id_ed25519_s02}"
S02_HEALTH_URL="http://127.0.0.1:18080/v1/health"
COMPOSE_SRC="deploy/s02/docker-compose.yml"
COMPOSE_DST="/opt/xm/omr-stack/docker-compose.yml"
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=10)

if [ ! -f "$KEY" ]; then
  echo "缺少 S04→S02 部署密钥: $KEY" >&2
  echo "生成: ssh-keygen -t ed25519 -N '' -f $KEY -C omr-ci-s04-to-s02" >&2
  echo "授权: 把 $KEY.pub 追加到 S02 的 /root/.ssh/authorized_keys" >&2
  exit 1
fi

echo "== 同步 S02 compose（$COMPOSE_SRC → $S02_HOST:$COMPOSE_DST）=="
scp "${SSH_OPTS[@]}" "$COMPOSE_SRC" "$S02_HOST:$COMPOSE_DST"

echo "== 同步镜像到 S02（docker save | gzip | ssh docker load）=="
docker save omr-service:v1 | gzip -1 | ssh "${SSH_OPTS[@]}" "$S02_HOST" 'gunzip | docker load'

echo "== 重建 S02 OMR 容器 =="
ssh "${SSH_OPTS[@]}" "$S02_HOST" 'cd /opt/xm/omr-stack && docker compose up -d --force-recreate'

echo "== S02 OMR 健康检查（最多 3 分钟）=="
for _ in $(seq 1 36); do
  code=$(ssh "${SSH_OPTS[@]}" "$S02_HOST" "curl -s -o /dev/null -w '%{http_code}' $S02_HEALTH_URL || true")
  if [ "$code" = "200" ]; then
    echo "S02 OMR healthy"
    exit 0
  fi
  echo "  等待中... ($code)"
  sleep 5
done

echo "S02 OMR 健康检查超时" >&2
ssh "${SSH_OPTS[@]}" "$S02_HOST" 'docker logs --tail 30 xm-omr' >&2 || true
exit 1
