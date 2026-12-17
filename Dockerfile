FROM python:3.12-slim-bookworm
# 使用国内镜像源（bookworm 用 deb822 格式的 debian.sources，老格式 .list 也一并处理）
RUN set -eux; \
    for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do \
        [ -f "$f" ] && sed -i 's|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g; s|security.debian.org|mirrors.tuna.tsinghua.edu.cn|g' "$f" || true; \
    done

RUN apt-get update && apt-get install -y --no-install-recommends \
    libzbar0 libjpeg-dev zlib1g-dev libgl1 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# PaddleOCR 2.7.3 仍依赖 pkg_resources：python:3.12-slim 的 pip 不再自带 setuptools，
# 且新版 setuptools(>=81) 已移除 pkg_resources，因此固定到 79.0.1。
# 缺失时启动日志报 "PaddleOCR 初始化失败: No module named 'setuptools'"（个人信息 OCR 不可用）。
# 单独一层安装，避免每次改 Dockerfile 都触发上面的重型依赖层重建。
RUN pip install --no-cache-dir "setuptools==79.0.1" -i https://pypi.tuna.tsinghua.edu.cn/simple

# nacos-sdk-python：主依赖装的 protobuf 是 3.20.2（paddle 要求），SDK 需要更高版本，
# 因此用 --no-deps 安装并打补丁去掉 protobuf 运行时版本校验（与本地 Windows 环境一致）
COPY requirements-nacos.txt .
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir --no-deps -r requirements-nacos.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip install --no-cache-dir aiofiles aiohttp alibabacloud_kms20160120 alibabacloud_tea_openapi -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && python scripts/patch_nacos_protobuf.py

# opencv-python（paddleocr 依赖）运行期还需要 glib/图形库，放在 pip 层之后单独安装，
# 这样后续调整镜像不会让 pip 层缓存失效
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# 内置 PaddleOCR 模型（det/rec/cls），生产无外网 DNS 不能运行期下载
COPY models/ /app/models/

COPY omr_service/ ./omr_service/
COPY .env.example .env.example

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8080/v1/health || exit 1

# app 在 main() 内部创建（uvicorn.run），不能用 "module:app" 形式启动
ENTRYPOINT ["python", "-m", "omr_service.main"]
