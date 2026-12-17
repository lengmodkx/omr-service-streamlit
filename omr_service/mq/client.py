"""Redis 连接管理"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import redis

from omr_service.config import OmrConfig

if TYPE_CHECKING:
    from omr_service.config import OmrSettings

logger = logging.getLogger(__name__)



def _build_redis_client(
    *,
    host: str,
    port: int,
    password: str | None,
    db: int,
    timeout: float,
    ssl: bool = False,
    sentinel_master: str = "",
    sentinel_nodes: str = "",
    sentinel_password: str = "",
):
    """构建 Redis 客户端。

    生产环境走 Sentinel 高可用（哨兵 3 节点，主从 S05+S03）；
    本地/调试环境未配置哨兵时回退直连 host:port。
    """
    if sentinel_master and sentinel_nodes:
        from redis.sentinel import Sentinel

        nodes: list[tuple[str, int]] = []
        for item in str(sentinel_nodes).split(","):
            item = item.strip()
            if not item:
                continue
            h, _, p = item.partition(":")
            try:
                port = int(p) if p else 26379
            except ValueError as exc:
                raise ValueError(f"非法的 Redis 哨兵节点配置: {item!r}（应为 host:port）") from exc
            nodes.append((h, port))
        if nodes:
            # 哨兵节点自身可能启用 requirepass，需与数据节点密码分开配置
            sentinel_kwargs = {"password": sentinel_password} if sentinel_password else None
            sentinel = Sentinel(
                nodes,
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
                ssl=ssl,
                sentinel_kwargs=sentinel_kwargs,
            )
            client = sentinel.master_for(
                sentinel_master,
                password=password or None,
                db=db,
                decode_responses=True,
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
                ssl=ssl,
            )
            logger.info("Redis Sentinel 模式: master=%s, nodes=%s, db=%s", sentinel_master, nodes, db)
            return client
    return redis.Redis(
        host=host,
        port=port,
        password=password or None,
        db=db,
        decode_responses=True,
        socket_connect_timeout=timeout,
        socket_timeout=timeout,
        ssl=ssl,
    )

def get_redis_client(settings: "OmrSettings | None" = None) -> redis.Redis:
    """返回已连接的 Redis 客户端.

    Args:
        settings: OmrSettings 实例；为 None 时回退到 OmrConfig.from_env().
    """
    if settings is not None:
        client = _build_redis_client(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            db=settings.redis_db,
            timeout=10,
            sentinel_master=getattr(settings, "redis_sentinel_master", ""),
            sentinel_nodes=getattr(settings, "redis_sentinel_nodes", ""),
            sentinel_password=getattr(settings, "redis_sentinel_password", ""),
        )
    else:
        cfg = OmrConfig.from_env()
        client = _build_redis_client(
            host=cfg.redis_host,
            port=cfg.redis_port,
            password=cfg.redis_password,
            db=cfg.redis_db,
            timeout=cfg.redis_timeout,
            ssl=cfg.redis_ssl,
            sentinel_master=getattr(cfg, "redis_sentinel_master", ""),
            sentinel_nodes=getattr(cfg, "redis_sentinel_nodes", ""),
            sentinel_password=getattr(cfg, "redis_sentinel_password", ""),
        )
    client.ping()
    logger.info("Redis 连接成功: %s:%s/%s",
                client.connection_pool.connection_kwargs.get("host"),
                client.connection_pool.connection_kwargs.get("port"),
                client.connection_pool.connection_kwargs.get("db"))
    return client


class MqClient:
    """Redis 连接封装"""

    def __init__(self, cfg: OmrConfig):
        self.cfg = cfg
        self._client: Optional[redis.Redis] = None

    def connect(self) -> "MqClient":
        self._client = _build_redis_client(
            host=self.cfg.redis_host,
            port=self.cfg.redis_port,
            password=self.cfg.redis_password,
            db=self.cfg.redis_db,
            timeout=self.cfg.redis_timeout,
            ssl=self.cfg.redis_ssl,
            sentinel_master=getattr(self.cfg, "redis_sentinel_master", ""),
            sentinel_nodes=getattr(self.cfg, "redis_sentinel_nodes", ""),
            sentinel_password=getattr(self.cfg, "redis_sentinel_password", ""),
        )
        # 测试连接
        self._client.ping()
        logger.info("Redis 连接成功: %s:%s/%s", self.cfg.redis_host, self.cfg.redis_port, self.cfg.redis_db)
        return self

    @property
    def redis(self) -> redis.Redis:
        if self._client is None:
            raise RuntimeError("Redis 未连接，请先调用 connect()")
        return self._client

    def close(self):
        if self._client:
            try:
                self._client.close()
            except Exception as e:
                logger.warning("关闭 Redis 失败: %s", e)
