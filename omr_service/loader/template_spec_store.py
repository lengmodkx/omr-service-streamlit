"""黄金模板解析配置的 Redis 持久化。

识别任务依赖 ``TemplateStore``（进程内内存）里的模板缓存，而该缓存有三个天然缺口：

1. OMR 服务重启后缓存清空；
2. 模板 TTL（默认 1 小时）到期被剔除；
3. 多实例部署时 HTTP 解析只落在一台实例，MQ 任务却被其它实例消费。

任何一条命中，批量识别都会以「模板未找到(code=4)」永久失败。这里在模板解析成功后，
把**解析请求**（黄金模板图片 URL + 框题列 + 个人信息区 / 主观题区 + 页码）写入 Redis；
识别任务遇到缓存缺失时按这份配置重建缓存，不再依赖「当初解析模板的那一个进程」。

只存解析配置（几十 KB 的 JSON），不存模板图片与气泡网格——重建时走原有
``OmrService.parse_golden_template`` 重新下载图片、生成气泡，避免缓存格式与引擎版本漂移。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _as_int(value: Any, default: int = 0) -> int:
    """int() 安全包装：脏配置（None/空串/非数字）回退默认值。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class TemplateSpecStore:
    """模板解析配置存储（Redis Hash：field=页码，value=解析请求 JSON）。"""

    def __init__(
        self,
        redis_client: Optional[Any],
        ttl_seconds: int = 7 * 24 * 3600,
        key_prefix: str = "omr:template:spec",
    ):
        self._redis = redis_client
        self._ttl = max(0, _as_int(ttl_seconds, 0))
        self._prefix = key_prefix or "omr:template:spec"

    @property
    def enabled(self) -> bool:
        return self._redis is not None

    def _key(self, template_id: int) -> str:
        return f"{self._prefix}:{int(template_id)}"

    def save(self, template_id: int, page_index: int, spec: Dict[str, Any]) -> None:
        """保存/覆盖某一页的解析配置。

        失败只记日志：持久化是「重建缓存」的增强能力，不能影响本次解析结果。
        """
        if self._redis is None:
            return
        try:
            payload = json.dumps(spec, ensure_ascii=False, default=str)
            key = self._key(template_id)
            self._redis.hset(key, str(_as_int(page_index)), payload)
            if self._ttl > 0:
                self._redis.expire(key, self._ttl)
        except Exception:
            logger.warning("模板解析配置持久化失败: template_id=%s page=%s", template_id, page_index, exc_info=True)

    def load_pages(self, template_id: int) -> List[Dict[str, Any]]:
        """按页码升序返回该模板所有已持久化的解析配置。"""
        if self._redis is None:
            return []
        try:
            raw = self._redis.hgetall(self._key(template_id)) or {}
        except Exception:
            logger.warning("模板解析配置读取失败: template_id=%s", template_id, exc_info=True)
            return []

        pages: List[Dict[str, Any]] = []
        for field, value in raw.items():
            try:
                spec = json.loads(value)
            except (TypeError, ValueError):
                logger.warning("模板解析配置损坏，已跳过: template_id=%s field=%s", template_id, field)
                continue
            if isinstance(spec, dict):
                pages.append(spec)
        pages.sort(key=lambda item: _as_int(item.get("page_index")))
        return pages

    def delete(self, template_id: int) -> None:
        """删除模板的持久化配置（模板删除/重新框题后不再使用旧配置）。"""
        if self._redis is None:
            return
        try:
            self._redis.delete(self._key(template_id))
        except Exception:
            logger.warning("模板解析配置删除失败: template_id=%s", template_id, exc_info=True)
