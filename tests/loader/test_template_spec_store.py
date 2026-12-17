"""模板解析配置持久化（TemplateSpecStore）单元测试"""
import json

from omr_service.loader.template_spec_store import TemplateSpecStore


class FakeRedis:
    """最小 Redis Hash 假实现（只覆盖 TemplateSpecStore 用到的命令）"""

    def __init__(self):
        self.hashes = {}
        self.expires = {}

    def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[str(field)] = value
        return 1

    def expire(self, key, ttl):
        self.expires[key] = ttl
        return True

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def delete(self, key):
        self.hashes.pop(key, None)
        self.expires.pop(key, None)
        return 1


def _spec(template_id: int, page_index: int) -> dict:
    return {
        "template_id": template_id,
        "template_image_url": f"http://minio/t{template_id}/{page_index}.png",
        "columns": [{"x1": 1, "y1": 2, "x2": 3, "y2": 4, "start_q": 1, "num_q": 5}],
        "personal_info_region": [],
        "subjective_regions": [],
        "page_index": page_index,
    }


def test_save_and_load_pages_sorted_by_page_index():
    store = TemplateSpecStore(FakeRedis(), ttl_seconds=60)
    store.save(9, 1, _spec(9, 1))
    store.save(9, 0, _spec(9, 0))

    pages = store.load_pages(9)

    assert [p["page_index"] for p in pages] == [0, 1]
    assert pages[0]["template_image_url"].endswith("/0.png")


def test_multi_page_config_is_merged_not_replaced():
    """同一模板多页解析：各页配置都要保留，否则重建后会缺页"""
    store = TemplateSpecStore(FakeRedis())
    store.save(9, 0, _spec(9, 0))
    store.save(9, 1, _spec(9, 1))

    assert len(store.load_pages(9)) == 2


def test_save_sets_expire():
    redis = FakeRedis()
    store = TemplateSpecStore(redis, ttl_seconds=120)
    store.save(9, 0, _spec(9, 0))

    assert redis.expires["omr:template:spec:9"] == 120


def test_load_pages_skips_corrupted_entry():
    redis = FakeRedis()
    store = TemplateSpecStore(redis)
    redis.hset("omr:template:spec:9", "0", json.dumps(_spec(9, 0)))
    redis.hset("omr:template:spec:9", "1", "{not-json")

    pages = store.load_pages(9)

    assert len(pages) == 1
    assert pages[0]["page_index"] == 0


def test_disabled_store_is_noop():
    store = TemplateSpecStore(None)
    store.save(9, 0, _spec(9, 0))

    assert store.enabled is False
    assert store.load_pages(9) == []


def test_delete_removes_all_pages():
    redis = FakeRedis()
    store = TemplateSpecStore(redis)
    store.save(9, 0, _spec(9, 0))
    store.delete(9)

    assert store.load_pages(9) == []
