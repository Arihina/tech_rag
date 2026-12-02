from __future__ import annotations

"""Гибридный поиск по techdocs: exact + BM25 + kNN + sparse, RRF-фьюжн.

Веса RRF: exact > bm25 = dense = sparse. exact-ветка ловит known-item (DOI,
точный title, авторы) и должна перевешивать лексические/семантические ветки,
когда она сработала.

score_threshold задаётся в косинусах (набор.score_threshold), конвертится в
OpenSearch ``_score`` через score_from_cosine и применяется ТОЛЬКО к kNN-ветке:
BM25 и sparse не имеют осмысленной шкалы для порога, их отсекает только глубина
каждой ветки.
"""

from collections import defaultdict

from opensearchpy import OpenSearch

from app.search.scoring import score_from_cosine

RRF_K = 60
# exact > bm25 = dense = sparse
EXACT_RRF_WEIGHT = 4.0
# Глубина каждой ветки = top_k * множитель (пул для фьюжна).
BRANCH_TOP_K_MULTIPLIER = 3
# Не более стольких чанков на одну статью в финальной выдаче.
MAX_CHUNKS_PER_DOC = 3


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    weights: list[float] | None = None,
    k: int = RRF_K,
) -> list[dict]:
    """Плоский RRF по произвольному числу отсортированных списков хитов."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict[str, float] = defaultdict(float)
    doc_lookup: dict[str, dict] = {}

    for list_idx, hits in enumerate(ranked_lists):
        weight = weights[list_idx]
        for rank, hit in enumerate(hits, start=1):
            doc_id = hit["_id"]
            scores[doc_id] += weight * (1.0 / (k + rank))
            doc_lookup.setdefault(doc_id, hit)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [{**doc_lookup[doc_id], "_rrf_score": score}
            for doc_id, score in ranked]


def aggregate_by_document(
    hits: list[dict],
    max_per_doc: int = MAX_CHUNKS_PER_DOC,
) -> list[dict]:
    """Не более ``max_per_doc`` чанков на статью, порядок по скорингу сохранён."""
    out: list[dict] = []
    counts: dict[str, int] = defaultdict(int)
    for hit in hits:
        doc_id = (hit.get("_source") or {}).get("document_id")
        if doc_id is None:
            out.append(hit)
            continue
        if counts[doc_id] >= max_per_doc:
            continue
        counts[doc_id] += 1
        out.append(hit)
    return out


def hybrid_search(
    rag_id: str,
    query: str,
    dense: list[float],
    sparse: dict[str, float],
    /,
    *,
    client: OpenSearch,
    index: str,
    top_k: int,
    score_threshold: float | None = None,
    exact_weight: float = EXACT_RRF_WEIGHT,
) -> list[dict]:
    """Выполняет 4 ветки и сливает их RRF-фьюжном. Возвращает хиты,
    отсортированные по fused-скору (``_rrf_score``)."""
    from app.search.branches import (
        bm25_branch,
        exact_branch,
        knn_branch,
        sparse_branch,
    )

    branch_top_k = max(top_k * BRANCH_TOP_K_MULTIPLIER, 10)
    knn_min_score = (
        score_from_cosine(score_threshold)
        if score_threshold is not None else None
    )

    ranked_lists = [
        exact_branch(rag_id, query, branch_top_k, client=client, index=index),
        bm25_branch(rag_id, query, branch_top_k, client=client, index=index),
        knn_branch(rag_id, dense, branch_top_k, knn_min_score,
                   client=client, index=index),
        sparse_branch(rag_id, sparse, branch_top_k, client=client, index=index),
    ]
    weights = [exact_weight, 1.0, 1.0, 1.0]

    return reciprocal_rank_fusion(ranked_lists, weights=weights)
