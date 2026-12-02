from __future__ import annotations

import logging

from fastapi import APIRouter
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from app.db.database import AsyncSessionLocal

router = APIRouter(tags=["ops"])
logger = logging.getLogger("tech_rag.health")


def _opensearch_ok() -> bool:
    try:
        from app.clients.opensearch import make_opensearch_client
        return bool(make_opensearch_client().ping())
    except Exception:
        logger.warning("opensearch недоступен", exc_info=True)
        return False


def _ollama_ok() -> bool:
    try:
        from app.core.llm import _client
        _client.list()
        return True
    except Exception:
        logger.warning("ollama недоступен", exc_info=True)
        return False


def _ingestion_ok() -> bool:
    try:
        from app.clients.ingest import IngestClient
        return IngestClient().ping()
    except Exception:
        logger.warning("ingestion недоступен", exc_info=True)
        return False


async def _postgres_ok() -> bool:
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        logger.warning("postgres недоступен", exc_info=True)
        return False


@router.get("/health")
async def health() -> dict:
    # Liveness: публичный, без обращений к БД/OpenSearch/Ollama/ingestion.
    return {"status": "ok"}


@router.get("/health/ready")
async def ready() -> dict:
    # Readiness: показывает зависимости, поэтому доступен только под токеном.
    postgres = await _postgres_ok()
    opensearch = await run_in_threadpool(_opensearch_ok)
    ollama = await run_in_threadpool(_ollama_ok)
    ingestion = await run_in_threadpool(_ingestion_ok)

    ready_ = postgres and opensearch and ollama and ingestion
    return {
        "status": "ready" if ready_ else "not_ready",
        "postgres": postgres,
        "opensearch": opensearch,
        "ollama": ollama,
        "ingestion": ingestion,
    }
