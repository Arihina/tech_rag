from __future__ import annotations

"""OpenSearch — только чтение techdocs.

Индекс наполняется ingestion, tech_rag его никогда не создаёт и не изменяет.
"""

from opensearchpy import OpenSearch

from app.core.config import settings


def make_opensearch_client() -> OpenSearch:
    auth = (
        (settings.OPENSEARCH_USER, settings.OPENSEARCH_PASSWORD)
        if settings.OPENSEARCH_USER
        else None
    )
    return OpenSearch(
        hosts=[settings.OPENSEARCH_URL],
        http_auth=auth,
        verify_certs=bool(auth),
        timeout=settings.OPENSEARCH_TIMEOUT,
    )
