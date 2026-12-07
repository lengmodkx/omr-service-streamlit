"""模板缓存「页数不全」补页回归测试.

背景（2026-12-07 生产事故）：两套 OMR 实例轮流接收 HTTP 预热请求时，
page0 落在实例 A、page1 落在实例 B，两个实例内存缓存各只有 1 页；
MQ 批量识别命中"缓存存在但页数不足"，直接拿 1 页模板去比 2 页答题卡，
整批 30 份全部失败（答题卡图片页数(2)与模板页数(1)不一致）。

修复后：
- BatchJobHandler._get_or_load_template 发现缓存页数 < 持久化页数时触发补页；
- OmrService.rebuild_cached_template 只重放缺失页（已缓存页跳过）。
"""
from unittest.mock import MagicMock

import numpy as np

from omr_service.core.service import OmrService
from omr_service.loader.template_store import CachedTemplate, TemplateStore
from omr_service.mq.job_handler import BatchJobHandler


def _cached(pages):
    return CachedTemplate(
        standard_template=None,
        personal_info=[],
        subjective_regions=[],
        page_images={p: np.zeros((4, 4, 3), dtype=np.uint8) for p in pages},
    )


def _make_handler(store, service):
    cfg = MagicMock()
    cfg.redis_result_stream = "omr:batch:result"
    cfg.redis_job_stream = "omr:batch:job"
    cfg.omr_max_retry = 3
    cfg.ocr_confidence_threshold = 0.3
    cfg.ocr_timeout_seconds = 30.0
    cfg.crop_output_dir = "./omr_crops"
    cfg.crop_base_url = None
    return BatchJobHandler(cfg, store, MagicMock(), MagicMock(), MagicMock(), service=service)


def test_get_or_load_template_rebuilds_when_cached_pages_incomplete():
    """缓存只有 1 页、持久化配置有 2 页时，必须触发补页而不是直接返回残缺缓存。"""
    partial = _cached([0])
    full = _cached([0, 1])

    store = MagicMock()
    store.get.side_effect = [partial, partial, full]  # 首读残缺 → 双检仍残缺 → 补页后完整

    service = MagicMock()
    service.spec_page_count.return_value = 2
    service.rebuild_cached_template.return_value = True

    handler = _make_handler(store, service)
    tpl = handler._get_or_load_template(123)

    assert tpl is full, "补页后应返回包含两页的缓存"
    service.rebuild_cached_template.assert_called_once_with(123, 2)


def test_get_or_load_template_returns_cache_when_pages_complete():
    """缓存页数已齐全时不应触发补页（避免每次识别都重复下载模板图）。"""
    full = _cached([0, 1])
    store = MagicMock()
    store.get.return_value = full

    service = MagicMock()
    service.spec_page_count.return_value = 2

    handler = _make_handler(store, service)
    assert handler._get_or_load_template(123) is full
    service.rebuild_cached_template.assert_not_called()


class _FakeSpecStore:
    """最小持久化配置桩：按页返回解析请求。"""

    def __init__(self, pages):
        self._pages = pages

    def load_pages(self, template_id):
        return list(self._pages)


def test_rebuild_cached_template_parses_only_missing_pages():
    """只重放缺失页：已缓存的 page0 不重复解析，缺失的 page1 补上后缓存为 2 页。"""
    service = object.__new__(OmrService)
    service.template_store = TemplateStore()
    service.template_spec_store = _FakeSpecStore(
        [
            {"template_id": 1, "template_image_url": "http://x/p0.jpg", "page_index": 0, "columns": []},
            {"template_id": 1, "template_image_url": "http://x/p1.jpg", "page_index": 1, "columns": []},
        ]
    )
    # 已缓存 page0（模拟 HTTP 预热只落在本实例的一页）
    service.template_store.set(1, _cached([0]))

    parsed = []

    def fake_parse(request, with_preview=True):
        parsed.append(request.get("page_index"))
        # 模拟真实 parse_golden_template：把该页图片写入缓存（template_store.set 会合并旧页）
        service.template_store.set(1, _cached([request.get("page_index")]))
        return {"template_id": 1, "answers": {}, "bubbles": []}

    service.parse_golden_template = fake_parse

    assert service.rebuild_cached_template(1, 2) is True
    assert parsed == [1], "只应补缺失的 page1"
    cached = service.template_store.get(1)
    assert set(cached.page_images.keys()) == {0, 1}
