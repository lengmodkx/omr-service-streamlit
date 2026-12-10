#!/usr/bin/env bash
# 把 OMR 镜像与 compose 同步到所有副本节点（S02 / S06）并重建（在 S04 上执行，CI 调用）
#
# 背景：生产没有内网 registry，S04 构建完镜像后必须同步到各副本节点；
#       否则各套 OMR 代码/镜像版本不一致（历史上导致多页模板页数判断不一致、整批失败）。
# 前置：S04 上存在 /root/.ssh/id_ed25519_s02，且公钥已加入 S02 与 S06 的 authorized_keys
#       （S04 的 ~/.ssh/config 已配 192.168.3.140 → 该密钥）。
# 用法（在 /opt/xm/omr-src 下）：
#   bash deploy/deploy-s02.sh                 # 同步 S02 + S06（默认）
#   OMR_REPLICAS="root@192.168.3.230" bash deploy/deploy-s02.sh   # 只发指定节点
#   OMR_STRICT=1 bash deploy/deploy-s02.sh    # 节点不可达时整体失败（默认仅告警跳过）
set -uo pipefail

KEY="${OMR_REPLICA_KEY:-/root/.ssh/id_ed25519_s02}"
STAGING_COMPOSE_DST="/opt/xm/omr-stack/docker-compose.yml"
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=10)
STRICT="${OMR_STRICT:-0}"
REPLICAS="${OMR_REPLICAS:-root@192.168.3.230 root@192.168.3.140}"

if [ ! -f "$KEY" ]; then
  echo "缺少副本部署密钥: $KEY" >&2
  echo "生成: ssh-keygen -t ed25519 -N '' -f $KEY -C omr-ci-s04-to-replicas" >&2
  echo "授权: 把 $KEY.pub 追加到各副本节点 /root/.ssh/authorized_keys" >&2
  exit 1
fi

# 节点 → compose 模板 / 健康检查地址（端口不同）
compose_for() {
  case "$1" in
    *192.168.3.230*) echo "deploy/s02/docker-compose.yml" ;;
    *192.168.3.140*) echo "deploy/s06/docker-compose.yml" ;;
    *) echo "" ;;
  esac
}
health_for() {
  case "$1" in
    *192.168.3.230*) echo "http://127.0.0.1:18080/v1/health" ;;
    *192.168.3.140*) echo "http://127.0.0.1:8080/v1/health" ;;
    *) echo "" ;;
  esac
}

sync_node() {
  local host="$1"
  local compose health
  compose="$(compose_for "$host")"
  health="$(health_for "$host")"
  if [ -z "$compose" ] || [ -z "$health" ]; then
    echo "!! 未识别节点 $host（缺少 compose/健康地址映射）" >&2
    return 1
  fi
  echo "== [$host] 同步 compose（$compose）=="
  if ! scp "${SSH_OPTS[@]}" "$compose" "$host:$STAGING_COMPOSE_DST"; then
    return 1
  fi
  echo "== [$host] 同步镜像（docker save | gzip | ssh docker load）=="
  if ! docker save omr-service:v1 | gzip -1 | ssh "${SSH_OPTS[@]}" "$host" 'gunzip | docker load' | tail -1; then
    return 1
  fi
  echo "== [$host] 重建容器 =="
  if ! ssh "${SSH_OPTS[@]}" "$host" 'cd /opt/xm/omr-stack && docker compose up -d --force-recreate'; then
    return 1
  fi
  echo "== [$host] 健康检查（最多 3 分钟）=="
  for _ in $(seq 1 36); do
    local code
    code=$(ssh "${SSH_OPTS[@]}" "$host" "curl -s -o /dev/null -w '%{http_code}' $health || true")
    if [ "$code" = "200" ]; then
      echo "   [$host] healthy"
      return 0
    fi
    echo "   [$host] 等待中... ($code)"
    sleep 5
  done
  echo "!! [$host] 健康检查超时" >&2
  ssh "${SSH_OPTS[@]}" "$host" 'docker logs --tail 30 xm-omr' >&2 || true
  return 1
}

FAILED=""
for host in $REPLICAS; do
  if ! sync_node "$host"; then
    FAILED="$FAILED $host"
  fi
done

if [ -n "$FAILED" ]; then
  echo "!! 以下副本节点同步失败:$FAILED" >&2
  [ "$STRICT" = "1" ] && exit 1
  echo "（非严格模式：跳过失败节点，S04 主实例不受影响）"
fi
echo "OMR 副本同步完成"
