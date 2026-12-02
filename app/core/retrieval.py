from __future__ import annotations

"""Read-only retrieval по техническому корпусу techdocs (OpenSearch).

tech_rag больше не держит собственный retrieval-стек (Qdrant, bge-m3, BM25):
- векторизация запроса — HTTP к ingestion ``POST /embed``;
- конфиг набора (top_k, score_threshold) — ``GET /v1/internal/rags/{id}``;
- поиск — три ветки (BM25/kNN/sparse) + exact-ветка, RRF-фьюжн по OpenSearch.

Никаких побочных эффектов на импорте: клиенты создаются лениво, при первом
запросе. ``retrieve()`` остаётся синхронным (его вызывает ``stream_answer`` в
threadpool), поэтому и OpenSearch, и httpx здесь синхронные.
"""

import logging
import threading
import time
import uuid

from opensearchpy import OpenSearch

from app.clients.embed import EmbedClient, EmbedError
from app.clients.ingest import IngestClient, IngestError, RagConfig, RagNotFound
from app.clients.opensearch import make_opensearch_client
from app.core.config import settings
from app.search.hybrid import (
    aggregate_by_document,
    hybrid_search,
)

logger = logging.getLogger("tech_rag.retrieval")

type DocResult = dict

# Как часто перечитывать конфиг набора из ingestion (top_k/score_threshold).
_CONFIG_TTL_SECONDS = 30.0


class CorpusUnavailableError(RuntimeError):
    """Корпус технической документации пуст/недоступен или неверно настроен.

    Отличается от «ответ не найден»: здесь нельзя искать в принципе, и
    пользователю надо сказать «корпус недоступен», а не «не нашёл ответ».
    """


_embed_client: EmbedClient | None = None
_ingest_client: IngestClient | None = None
_os_client: OpenSearch | None = None
_clients_lock = threading.Lock()

_config_cache: dict = {"config": None, "ts": 0.0}


def _get_embed_client() -> EmbedClient:
    global _embed_client
    if _embed_client is None:
        with _clients_lock:
            if _embed_client is None:
                _embed_client = EmbedClient()
    return _embed_client


def _get_ingest_client() -> IngestClient:
    global _ingest_client
    if _ingest_client is None:
        with _clients_lock:
            if _ingest_client is None:
                _ingest_client = IngestClient()
    return _ingest_client


def _get_os_client() -> OpenSearch:
    global _os_client
    if _os_client is None:
        with _clients_lock:
            if _os_client is None:
                _os_client = make_opensearch_client()
    return _os_client


def _first_page(pages) -> int | None:
    if isinstance(pages, (list, tuple)) and pages:
        pages = pages[0]
    if isinstance(pages, bool):
        return None
    if isinstance(pages, (int, float)):
        return int(pages)
    return None


def _format_authors(authors) -> str:
    if not authors:
        return ""
    if not isinstance(authors, (list, tuple)):
        authors = [authors]
    names = [str(a).strip() for a in authors if str(a).strip()]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} и {names[1]}"
    return f"{names[0]} и др."


def format_citation(source: dict) -> str:
    """Подпись цитаты из ``_source`` чанка.

    ``[1] Иванов и др., 2024, с. 12`` — здесь возвращается строка БЕЗ ``[n]``
    (номер добавляет генерация). При нехватке полей — ``filename``.
    """
    source = source or {}
    author_part = _format_authors(source.get("authors"))
    year = source.get("year")
    page = _first_page(source.get("pages"))

    parts: list[str] = []
    if author_part:
        parts.append(author_part)
    if year:
        parts.append(str(year))
    if page is not None:
        parts.append(f"с. {page}")

    if parts:
        return ", ".join(parts)
    filename = source.get("filename")
    if filename:
        return str(filename)
    return "источник"


def _resolve_config() -> RagConfig:
    """Конфиг технического набора с TTL-кэшем.

    Fail-closed по смыслу задачи: пустой набор или чужой индекс — это
    ``CorpusUnavailableError``, а не пустой поиск.
    """
    now = time.monotonic()
    cached = _config_cache.get("config")
    if cached is not None and now - _config_cache["ts"] < _CONFIG_TTL_SECONDS:
        return cached

    tech_rag_id = settings.tech_rag_id_uuid
    if tech_rag_id is None:
        raise CorpusUnavailableError(
            "TECH_RAG_ID не задан — корпус технической документации недоступен.")

    try:
        cfg = _get_ingest_client().get_rag(
            tech_rag_id, settings.tech_reader_user_id_uuid)
    except RagNotFound as exc:
        raise CorpusUnavailableError(
            f"технический набор {tech_rag_id} не найден: {exc}")
    except IngestError as exc:
        raise CorpusUnavailableError(f"ingestion недоступен: {exc}")

    if cfg.status == "empty":
        raise CorpusUnavailableError(
            "корпус технической документации пуст (статус empty).")

    if cfg.index_name not in {settings.TECHDOCS_INDEX_NAME, settings.TECHDOCS_ALIAS}:
        raise CorpusUnavailableError(
            f"набор указывает на индекс {cfg.index_name!r}, а не на techdocs.")

    _config_cache["config"] = cfg
    _config_cache["ts"] = now
    return cfg


def _backfill_missing_filenames(docs: list[DocResult]) -> None:
    """Fallback: если _source чанка не дал filename, подставить его через
    ingestion ``/v1/internal/documents/lookup`` (batch по document_id).

    В techdocs filename всегда лежит в _source, поэтому путь почти никогда не
    срабатывает; он оставлен как страховка на случай чанков без метаданных.
    """
    missing = [d for d in docs if not d.get("filename") and d.get("document_id")]
    if not missing:
        return

    ids: list[uuid.UUID] = []
    for d in missing:
        try:
            ids.append(uuid.UUID(str(d["document_id"])))
        except (ValueError, TypeError):
            continue
    if not ids:
        return

    try:
        mapping = _get_ingest_client().lookup_documents(
            settings.tech_reader_user_id_uuid, ids)
    except IngestError:
        logger.warning("documents/lookup упал — filename не подставлен",
                       exc_info=True)
        return

    by_id = {str(k): v for k, v in mapping.items()}
    for d in missing:
        name = by_id.get(str(d["document_id"]))
        if name:
            d["filename"] = name
            d["citation"] = format_citation({
                "filename": name,
                "authors": d.get("authors"),
                "year": d.get("year"),
                "pages": d.get("pages"),
            })
            d["source"] = d["citation"]


def _hit_to_doc(hit: dict) -> DocResult:
    source = hit.get("_source") or {}
    citation = format_citation(source)
    return {
        "text": source.get("content", ""),
        "source": citation,
        "chunk_id": str(hit.get("_id", "")),
        "score": float(hit.get("_rrf_score", 0.0)),
        "document_id": source.get("document_id"),
        "filename": source.get("filename"),
        "title": source.get("title"),
        "authors": source.get("authors"),
        "year": source.get("year"),
        "pages": source.get("pages"),
        "doi": source.get("doi"),
        "citation": citation,
    }


def retrieve(
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
) -> list[DocResult]:
    """Гибридный поиск по techdocs с фильтром rag_id = TECH_RAG_ID.

    Возвращает до ``top_k`` чанков (не более 3 на статью), отсортированных по
    fused-скору RRF. Бросает ``CorpusUnavailableError``, когда корпус
    недоступен/пуст/настроен неверно или упали ingestion/OpenSearch.
    """
    query = (query or "").strip()
    if not query:
        return []

    cfg = _resolve_config()
    top_k = top_k or cfg.top_k
    if score_threshold is None:
        score_threshold = cfg.score_threshold

    try:
        items = _get_embed_client().embed([query], pool="query")
    except EmbedError as exc:
        raise CorpusUnavailableError(f"векторизация недоступна: {exc}")

    if not items:
        return []

    try:
        hits = hybrid_search(
            str(cfg.id), query, items[0].dense, items[0].sparse,
            client=_get_os_client(),
            index=settings.search_index,
            top_k=top_k,
            score_threshold=score_threshold,
        )
    except Exception as exc:
        logger.warning("OpenSearch недоступен: %s", exc, exc_info=True)
        raise CorpusUnavailableError(f"OpenSearch недоступен: {exc}")

    hits = aggregate_by_document(hits)
    docs = [_hit_to_doc(hit) for hit in hits[:top_k]]
    _backfill_missing_filenames(docs)
    return docs
