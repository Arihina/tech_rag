from __future__ import annotations

"""Клиент к ingestion ``/v1/internal/*`` на внутреннем порту 8012.

Две ручки:
- ``GET /v1/internal/rags/{id}`` — конфиг технического набора;
- ``POST /v1/internal/documents/lookup`` — batch-подстановка filename по
  списку document_id (fallback для цитат).

``user_id`` уходит query-параметром, а не заголовком — таков контракт
/v1/internal/* (в отличие от платформенных ручек, где ``X-User-Id`` — заголовок).
"""

import logging
import uuid
from dataclasses import dataclass

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

_LOOKUP_BATCH_MAX = 100

_SERVICE_TOKEN_HEADER = "X-Internal-Service-Token"


@dataclass(frozen=True, slots=True)
class RagConfig:
    id: uuid.UUID
    name: str
    status: str
    kind: str
    visibility: str
    index_name: str
    prompt: str | None
    temperature: float
    top_k: int
    score_threshold: float


class RagNotFound(LookupError):
    """Набор с таким id не существует или недоступен для чтения."""


class IngestError(RuntimeError):
    """Ingestion недоступен или ответил ошибкой (в т.ч. 401)."""


class IngestClient:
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

    def get_rag(self, rag_id: uuid.UUID, user_id: uuid.UUID) -> RagConfig:
        try:
            response = self._client.get(
                f"/v1/internal/rags/{rag_id}",
                params={"user_id": str(user_id)},
            )
        except httpx.TransportError as exc:
            raise IngestError(f"ingestion недоступен: {exc}")

        if response.status_code == 404:
            raise RagNotFound(str(rag_id))
        if response.status_code != 200:
            raise IngestError(
                f"ingestion /v1/internal/rags/{rag_id} вернул "
                f"{response.status_code}: {response.text[:500]}")

        payload = response.json()
        return RagConfig(
            id=uuid.UUID(payload["id"]),
            name=payload["name"],
            status=payload["status"],
            kind=payload["kind"],
            visibility=payload["visibility"],
            index_name=payload["index_name"],
            prompt=payload["prompt"],
            temperature=payload["temperature"],
            top_k=payload["top_k"],
            score_threshold=payload["score_threshold"],
        )

    def lookup_documents(
        self,
        user_id: uuid.UUID,
        document_ids: list[uuid.UUID],
    ) -> dict[uuid.UUID, str]:
        """Batch-подстановка filename по массиву document_id."""
        if not document_ids:
            return {}

        seen: set[uuid.UUID] = set()
        unique_ids: list[uuid.UUID] = []
        for did in document_ids:
            if did not in seen:
                seen.add(did)
                unique_ids.append(did)

        if len(unique_ids) > _LOOKUP_BATCH_MAX:
            raise IngestError(
                f"lookup_documents: batch превышает лимит "
                f"({len(unique_ids)} > {_LOOKUP_BATCH_MAX}). "
                "Разбейте вызов на несколько.")

        try:
            response = self._client.post(
                "/v1/internal/documents/lookup",
                params={"user_id": str(user_id)},
                json={"document_ids": [str(d) for d in unique_ids]},
            )
        except httpx.TransportError as exc:
            raise IngestError(f"ingestion недоступен: {exc}")

        if response.status_code != 200:
            raise IngestError(
                f"ingestion /v1/internal/documents/lookup вернул "
                f"{response.status_code}: {response.text[:500]}")

        payload = response.json()
        return {
            uuid.UUID(entry["document_id"]): entry["filename"]
            for entry in payload.get("documents", [])
        }
