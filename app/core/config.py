from __future__ import annotations

import logging
from typing import Literal
from uuid import UUID

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("tech_rag.config")

MIN_PROD_TOKEN_LENGTH = 32


class Settings(BaseSettings):
    ENV: str = "dev"

    DB_HOST: str
    DB_PORT: int
    DB_USER: str
    DB_PASSWORD: str
    DB_NAME: str

    # --- ingestion: единственный writer технического корпуса ---
    # Внутренний порт 8012: /embed и /v1/internal/*.
    INGEST_INTERNAL_URL: str = "http://127.0.0.1:8012"
    # X-Internal-Service-Token на внутреннем порту ingestion. Значение должно
    # совпадать с INGEST_INTERNAL_SERVICE_TOKEN в ingest.env (это НЕ master-токен).
    INGEST_INTERNAL_TOKEN: str | None = None
    INGEST_TIMEOUT: float = 30.0

    # --- технический корпус (read-only) ---
    # UUID системного набора kind='technical' (= INGEST_TECH_RAG_ID в ingestion).
    # Генерируется один раз (uuidgen) и фиксируется в обоих конфигах; ingestion
    # инициализирует набор автоматически при старте.
    TECH_RAG_ID: str | None = None
    # Фиксированный user_id, от чьего имени tech_rag читает shared-корпус.
    # Набор visibility='shared', поэтому подходит любой UUID; по умолчанию —
    # системный all-zero UUID (он же tech_owner_id по умолчанию в ingestion).
    TECH_READER_USER_ID: str = "00000000-0000-0000-0000-000000000000"
    TECHDOCS_ALIAS: str = "techdocs"
    TECHDOCS_INDEX_NAME: str = "techdocs-v1"

    # --- OpenSearch (только чтение techdocs) ---
    OPENSEARCH_URL: str = "http://localhost:9200"
    OPENSEARCH_USER: str | None = None
    OPENSEARCH_PASSWORD: str | None = None
    OPENSEARCH_TIMEOUT: float = 30.0

    # --- Генерация ---
    OLLAMA_MODEL: str = "qwen3.6:35b"
    OLLAMA_HOST: str = "http://localhost:11434"

    ALLOW_GENERAL_ANSWER: bool = False

    OLLAMA_NUM_CTX: int = 8192
    OLLAMA_NUM_PREDICT: int | None = None
    MAX_CONTEXT_CHARS: int = 12000
    HISTORY_MAX_CHARS: int = 4000

    HISTORY_LIMIT: int = 10

    # --- Внутренняя аутентификация master -> агент ---
    # "off" допустим только для локальной разработки/тестов.
    INTERNAL_AUTH_MODE: Literal["off", "token", "assertion"] = "token"
    # Per-agent секрет, который выдаёт master. Хранится только в env/secret.
    MASTER_INTERNAL_TOKEN: str | None = None
    # Для этапа 2 (assertion). Пока не используется.
    MASTER_ASSERTION_PUBLIC_KEY: str | None = None
    # Пути без внутренней аутентификации. Только liveness, без данных.
    PUBLIC_PATHS: tuple[str, ...] = ("/health",)
    AGENT_ID: str = "tech_rag"

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        if self.ENV == "prod" and self.INTERNAL_AUTH_MODE == "off":
            raise ValueError("INTERNAL_AUTH_MODE=off запрещён при ENV=prod")

        if self.INTERNAL_AUTH_MODE == "token":
            if not self.MASTER_INTERNAL_TOKEN:
                raise ValueError(
                    "INTERNAL_AUTH_MODE=token требует MASTER_INTERNAL_TOKEN "
                    "(fail-closed): задайте секрет, выданный master."
                )
            if (
                self.ENV == "prod"
                and len(self.MASTER_INTERNAL_TOKEN) < MIN_PROD_TOKEN_LENGTH
            ):
                raise ValueError(
                    f"MASTER_INTERNAL_TOKEN короче {MIN_PROD_TOKEN_LENGTH} "
                    "символов (ENV=prod)"
                )

        if (
            self.INTERNAL_AUTH_MODE == "assertion"
            and not self.MASTER_ASSERTION_PUBLIC_KEY
        ):
            raise ValueError(
                "INTERNAL_AUTH_MODE=assertion требует "
                "MASTER_ASSERTION_PUBLIC_KEY"
            )

        if self.INTERNAL_AUTH_MODE == "off":
            logger.warning(
                "INTERNAL_AUTH_MODE=off: входящие запросы НЕ проверяются. "
                "Допустимо только для локальной разработки/тестов."
            )

        # Fail-closed для контура индексации: без токена ingestion вернёт 401,
        # без TECH_RAG_ID искать негде. В prod это блокирует старт.
        if self.ENV == "prod":
            if not self.INGEST_INTERNAL_TOKEN:
                raise ValueError(
                    "INGEST_INTERNAL_TOKEN обязателен при ENV=prod: вызовы "
                    "ingestion /embed и /v1/internal/* получат 401."
                )
            if not self.TECH_RAG_ID:
                raise ValueError(
                    "TECH_RAG_ID обязателен при ENV=prod: задайте UUID "
                    "технического набора (INGEST_TECH_RAG_ID в ingestion)."
                )
        else:
            if not self.INGEST_INTERNAL_TOKEN:
                logger.warning(
                    "INGEST_INTERNAL_TOKEN не задан: ingestion вернёт 401 на "
                    "/embed и /v1/internal/* (проверяет X-Internal-Service-Token)."
                )
            if not self.TECH_RAG_ID:
                logger.warning(
                    "TECH_RAG_ID не задан: корпус технической документации "
                    "будет недоступен. Задайте UUID (= INGEST_TECH_RAG_ID в "
                    "ingestion; генерация: uuidgen)."
                )

        if self.TECH_RAG_ID:
            try:
                UUID(self.TECH_RAG_ID)
            except ValueError:
                raise ValueError(
                    f"TECH_RAG_ID не является UUID: {self.TECH_RAG_ID!r}"
                )
        try:
            UUID(self.TECH_READER_USER_ID)
        except ValueError:
            raise ValueError(
                f"TECH_READER_USER_ID не является UUID: {self.TECH_READER_USER_ID!r}"
            )

        return self

    @property
    def db_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def tech_rag_id_uuid(self) -> UUID | None:
        """UUID технического набора или None, если не задан."""
        return UUID(self.TECH_RAG_ID) if self.TECH_RAG_ID else None

    @property
    def tech_reader_user_id_uuid(self) -> UUID:
        return UUID(self.TECH_READER_USER_ID)

    @property
    def search_index(self) -> str:
        """Индекс/алиас для чтения технического корпуса."""
        return self.TECHDOCS_ALIAS

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
