from __future__ import annotations

"""Ветви поиска по techdocs: BM25, kNN, sparse, exact.

Инвариант изоляции: ``rag_id`` — обязательный первый позиционный аргумент
каждой ветки (positional-only через ``/``), а ``bool.filter`` всегда начинается
с ``term: rag_id``. Индекс технического корпуса отдельный (techdocs), но фильтр
по набору — та же граница безопасности, что и в kb-v2: забытый фильтр означал
бы утечку чужих документов.

``_source`` во всех ветках отдаётся без тяжёлых ``content_vector`` и
``content_sparse``.
"""

from opensearchpy import OpenSearch

SEARCH_SOURCE_EXCLUDES = ["content_vector", "content_sparse"]


def _rag_filter(rag_id: str) -> dict:
    return {"term": {"rag_id": rag_id}}


def bm25_branch(
    rag_id: str, query: str, top_k: int, /,
    *, client: OpenSearch, index: str,
) -> list[dict]:
    """BM25 по content/title/headings/abstract (ru_en), отфильтрованный по rag_id."""
    body = {
        "size": top_k,
        "query": {"bool": {
            "filter": [_rag_filter(rag_id)],
            "must": [{"multi_match": {
                "query": query,
                "fields": ["content", "title^4", "headings^2", "abstract^1.5"],
            }}],
        }},
        "_source": {"excludes": SEARCH_SOURCE_EXCLUDES},
    }
    resp = client.search(index=index, body=body)
    return resp["hits"]["hits"]


def knn_branch(
    rag_id: str, query_vector: list[float], top_k: int,
    min_score: float | None, /,
    *, client: OpenSearch, index: str,
) -> list[dict]:
    """kNN по content_vector + pre-filter по rag_id + опциональный min_score.

    filter внутри knn — pre-filter (OpenSearch 2.4+, faiss), а не post-filter:
    без него top-k из ВСЕХ наборов мог бы целиком оказаться чужим.
    min_score применяется поверх результата knn (не внутри knn).
    """
    body: dict = {
        "size": top_k,
        "query": {"knn": {"content_vector": {
            "vector": query_vector,
            "k": top_k,
            "filter": _rag_filter(rag_id),
        }}},
        "_source": {"excludes": SEARCH_SOURCE_EXCLUDES},
    }
    if min_score is not None:
        body["min_score"] = min_score
    resp = client.search(index=index, body=body)
    return resp["hits"]["hits"]


def sparse_branch(
    rag_id: str, sparse_weights: dict[str, float], top_k: int, /,
    *, client: OpenSearch, index: str,
) -> list[dict]:
    """Sparse-ветка по content_sparse (rank_features).

    rank_feature работает по одному полю за раз, а content_sparse — плоский
    объект ``{"<token_id>": <weight>}``. Собираем bool.should из N
    rank_feature-подзапросов с boost'ом = весу токена; minimum_should_match=1,
    иначе bool с только filter + should не отдаст релевантности.
    """
    if not sparse_weights:
        return []

    should = [
        {"rank_feature": {
            "field": f"content_sparse.{token_id}",
            "boost": float(weight),
        }}
        for token_id, weight in sparse_weights.items()
    ]
    body = {
        "size": top_k,
        "query": {"bool": {
            "filter": [_rag_filter(rag_id)],
            "should": should,
            "minimum_should_match": 1,
        }},
        "_source": {"excludes": SEARCH_SOURCE_EXCLUDES},
    }
    resp = client.search(index=index, body=body)
    return resp["hits"]["hits"]


def exact_branch(
    rag_id: str, query: str, top_k: int, /,
    *, client: OpenSearch, index: str,
) -> list[dict]:
    """Exact-ветка для known-item: term по doi/title.keyword/authors и
    match_phrase по title. Для произвольных вопросов обычно пустая — это ок,
    RRF просто не учитывает пустой список."""
    query = (query or "").strip()
    if not query:
        return []

    body = {
        "size": top_k,
        "query": {"bool": {
            "filter": [_rag_filter(rag_id)],
            "should": [
                {"term": {"doi": {"value": query, "boost": 4.0}}},
                {"term": {"title.keyword": {"value": query, "boost": 3.0}}},
                {"term": {"authors": {"value": query, "boost": 2.0}}},
                {"match_phrase": {"title": {"query": query, "boost": 2.0}}},
            ],
            "minimum_should_match": 1,
        }},
        "_source": {"excludes": SEARCH_SOURCE_EXCLUDES},
    }
    resp = client.search(index=index, body=body)
    return resp["hits"]["hits"]
