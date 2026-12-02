from __future__ import annotations

"""Клиент к ingestion ``POST /embed`` на внутреннем порту 8012.

bge-m3 теперь живёт только в rag_ingestion_service: tech_rag — read-only
потребитель общего контура индексации и шлёт запросы на векторизацию по HTTP.
Возвращает dense + sparse по каждому тексту; префиксы для bge-m3 не нужны.
"""

import logging
from dataclasses import dataclass
from typing import Literal

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

# Заголовок, которым сервисы платформы доказывают ingestion своё авторство
# на внутреннем порту 8012.
_SERVICE_TOKEN_HEADER = "X-Internal-Service-Token"


@dataclass(frozen=True, slots=True)
class EmbedItem:
    dense: list[float]
    sparse: dict[str, float]


class EmbedError(RuntimeError):
    """Ingestion недоступен или ответил ошибкой (в т.ч. 401)."""


class EmbedClient:
    def __init__(self) -> None:
        token = settings.INGEST_INTERNAL_TOKEN
        headers = {_SERVICE_TOKEN_HEADER: token} if token else {}
        self._client = httpx.Client(
            base_url=settings.INGEST_INTERNAL_URL,
            timeout=settings.INGEST_TIMEOUT,
            headers=headers,
        )

    def close(self) -> None:
        self._client.close()

    def ping(self) -> bool:
        try:
            response = self._client.get("/health")
            return response.status_code == 200
        except Exception:
            logger.warning("ingestion недоступен (health)", exc_info=True)
            return False

    def embed(
        self,
        texts: list[str],
        pool: Literal["query", "ingest"] = "query",
    ) -> list[EmbedItem]:
        """Возвращает dense+sparse по каждому тексту в том же порядке."""
        if not texts:
            return []
        try:
            response = self._client.post(
                "/embed", json={"texts": texts, "pool": pool})
        except httpx.TransportError as exc:
            raise EmbedError(f"ingestion недоступен: {exc}")

        if response.status_code != 200:
            raise EmbedError(
                f"ingestion /embed вернул {response.status_code}: "
                f"{response.text[:500]}")

        payload = response.json()
        return [EmbedItem(dense=e["dense"], sparse=e["sparse"])
                for e in payload["embeddings"]]
