"""Spring Boot Actuator 兼容端点。

让 Spring Boot Admin（ruoyi-monitor）能把 OMR 识别服务纳管：
SBA 只认 `/actuator/health`（默认路径），Python 服务原生只有 `/v1/health`。
这里补两个只读端点，返回结构与 Actuator 大致一致，不含敏感信息。
"""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/actuator", tags=["actuator"])


@router.get("/health")
def health() -> dict:
    """健康检查（SBA 探活用）。"""
    return {"status": "UP"}


@router.get("/info")
def info() -> dict:
    """应用信息（SBA 详情页展示）。"""
    return {
        "app": {
            "name": "omr-service",
            "description": "OMR 答题卡识别服务（FastAPI + PaddleOCR）",
        }
    }
