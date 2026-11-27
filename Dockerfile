FROM python:3.12-slim-bookworm
# 使用国内镜像源（bookworm 用 deb822 格式的 debian.sources，老格式 .list 也一并处理）
RUN set -eux; \
    for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do \
        [ -f "$f" ] && sed -i 's|deb.debian.org|mirrors.aliyun.com|g; s|security.debian.org|mirrors.aliyun.com|g' "$f" || true; \
    done

RUN apt-get update && apt-get install -y --no-install-recommends \
    libzbar0 libjpeg-dev zlib1g-dev libgl1 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# opencv-python（paddleocr 依赖）运行期还需要 glib/图形库，放在 pip 层之后单独安装，
# 这样后续调整镜像不会让 pip 层缓存失效
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

COPY omr_service/ ./omr_service/
COPY .env.example .env.example

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8080/v1/health || exit 1

ENTRYPOINT ["uvicorn", "omr_service.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
