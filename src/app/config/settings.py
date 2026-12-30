"""Application configuration using Pydantic BaseSettings."""

import logging
import os
from pathlib import Path
from typing import ClassVar, Self

from dotenv import find_dotenv, load_dotenv
from pydantic import (
    Field,
    HttpUrl,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.utils.error import ConfigurationError

LITELLM_API_BASE_MESSAGE = "LITELLM_API_BASE must be a valid http:// or https:// URL"
LITELLM_API_KEY_MESSAGE = "LITELLM_API_KEY must hold printable ASCII characters only"
LOG_LEVEL_MESSAGE = "LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL"
CHUNK_OVERLAP_MESSAGE = "RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE"


class RagSettings(BaseSettings):
    """RAG-specific configuration for document indexing and retrieval."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        case_sensitive=True,
        extra="ignore",
        # A value can be a secret: validation errors never echo it.
        hide_input_in_errors=True,
    )

    # Database configuration
    DB_URL: str = Field(
        default="postgresql+asyncpg://rag_user:secret@127.0.0.1:15433/rag_db",
        description="PostgreSQL connection URL with asyncpg driver",
    )
    DB_POOL_SIZE: int = Field(
        default=5,
        description="Database connection pool size",
    )
    DB_MAX_OVERFLOW: int = Field(
        default=2,
        description="Maximum overflow connections beyond pool size",
    )

    # What EmbeddingGemma 2 expects and returns: constants, not settings. The width is
    # also written in src/liquibase/changelog/004-store-embeddinggemma-vectors.yaml.
    EMBEDDING_DIMENSIONS: ClassVar[int] = 768
    EMBEDDING_QUERY_PREFIX: ClassVar[str] = "task: search result | query: "
    EMBEDDING_DOCUMENT_PREFIX: ClassVar[str] = "title: none | text: "

    EMBEDDING_MODEL: str = Field(
        default="embeddinggemma-2",
        description="Name of EmbeddingGemma 2 on the LiteLLM proxy, stored with "
        "documents",
    )
    EMBEDDING_BATCH_SIZE: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Chunks embedded per request",
    )

    # A chunk and its titles stay below the 512 tokens llama.cpp accepts by default.
    CHUNK_SIZE: int = Field(
        default=300,
        ge=1,
        description="Maximum searchable leaf size in tokens (LlamaIndex tokenizer)",
    )
    CHUNK_OVERLAP: int = Field(
        default=50,
        ge=0,
        description="Token overlap when subdividing a long Markdown section",
    )
    # Recorded with each document: increase it when HierarchicalChunker cuts the same
    # text differently, so that the existing documents are seen as stale.
    CHUNKER_VERSION: ClassVar[int] = 2
    MAX_CHUNKS_PER_DOC: int = Field(
        default=2000,
        ge=1,
        description="Maximum number of chunks per document",
    )

    # Retrieval configuration
    TOP_K: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of top results to return in search",
    )
    SIMILARITY_THRESHOLD: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity threshold (0.0 = disabled)",
    )
    MAX_PARENT_TOKENS: int = Field(
        default=4096,
        ge=1,
        description="Maximum parent context size returned by hierarchical retrieval",
    )
    MAX_UPLOAD_BYTES: int = Field(
        default=5242880,
        ge=1,
        description="Maximum file upload size in bytes (5 MiB default)",
    )

    # Storage configuration
    STORAGE_TYPE: str = Field(
        default="local",
        description="Storage backend; only 'local' is implemented",
    )
    STORAGE_PATH: str = Field(
        default="~/.local/share/rag-experimentation/storage",
        validate_default=True,
        description="Directory of the source files; ~ is the home folder",
    )

    @field_validator("STORAGE_PATH")
    @classmethod
    def expand_home(cls, value: str) -> str:
        """Expand ~, which no shell does for a default or a line of .env."""
        return str(Path(value).expanduser())

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        """Refuse at start-up a pair of values that no document can be split with."""
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(CHUNK_OVERLAP_MESSAGE)
        return self


class Settings(BaseSettings):
    """
    Application settings with environment variable support.

    Configuration is loaded from:
    1. Environment variables
    2. .env file (in non-Docker environments)
    3. Default values defined below

    All settings are type-safe and validated by Pydantic.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
        # A value can be a secret: validation errors never echo it.
        hide_input_in_errors=True,
    )

    # Auto-load .env file in non-Docker environments
    if not os.getenv("DOCKER_ENV"):
        load_dotenv(find_dotenv(".env"))

    # Application metadata
    APP_NAME: str = Field(
        default="RAG experimentation",
        description="Application name displayed in API documentation",
    )
    APP_DESCRIPTION: str = Field(
        default="Ask questions about your documents with Gemma 4 and EmbeddingGemma 2",
        description="Application description for API documentation",
    )
    APP_VERSION: str = Field(
        default="0.1.0",
        description="Application version",
    )
    DEBUG: bool = Field(
        default=False,
        description="Log the SQL statements, without their values",
    )
    DEV_UI: bool = Field(
        default=False,
        description="Serve ADK's chat at /dev-ui and its debug routes, which show "
        "every conversation; for local development only",
    )

    # Logging configuration
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )

    # Agent configuration
    AGENT_NAME: str = Field(
        default="rag_agent",
        description="Primary agent name",
    )
    LITELLM_API_BASE: str = Field(
        default="http://127.0.0.1:4000/v1",
        description="Base URL of the LiteLLM proxy that serves the models",
    )
    LITELLM_API_KEY: SecretStr | None = Field(
        default=None,
        description="Key of the proxy when it asks for one; read it from a secret "
        "store, never from a file",
    )
    LITELLM_MODEL: str = Field(
        default="openai/gemma-4-12b",
        pattern=r"^openai/.+",
        description="Agent model: openai/ followed by its name on the proxy",
    )

    # Choice of the domain of a question
    DOMAIN_ROUTER_MODEL: str = Field(
        default="julia-1",
        description="Model that chooses the domain of each question: the name of a "
        "decision model on the proxy, or openai/ followed by the name of a chat model; "
        "empty, no model chooses",
    )
    DOMAIN_ROUTER_NOT_COVERED_KEYWORDS: str = Field(
        default="cuisine, sport, météo, histoire, santé, argent, jardinage, animaux",
        description="Subjects that no domain covers, in a few words: the model can "
        "choose them, as hors-sujet, instead of a domain; empty, it cannot",
    )
    DOMAIN_ROUTER_THRESHOLD: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Probability below which the answer of the model is not used: the "
        "question is out of domain (OOD) and the search covers every document",
    )

    # Names of the API, checked when ADK_API_TOKEN is not set
    ALLOWED_HOSTS: str = Field(
        default="",
        description="Host names, separated by commas, that the API answers to besides "
        "localhost, 127.0.0.1 and [::1] when ADK_API_TOKEN is not set",
    )

    # Access to the admin routes
    ADMIN_API_TOKEN: SecretStr | None = Field(
        default=None,
        description="Token of the admin routes, which are closed without it; read it "
        "from a secret store, never from a file",
    )

    # Gemini judge of eval/rag/correctness; the application never calls it
    EVAL_MODEL: str = Field(
        default="gemini-3.1-pro-preview",
        description="Vertex AI model that grades the agent's answers",
    )
    GOOGLE_CLOUD_PROJECT: str = Field(
        default="",
        description="GCP project of the judge",
    )
    GOOGLE_CLOUD_LOCATION: str = Field(
        default="global",
        description="GCP location of the judge",
    )

    # Agent directory (computed from project structure)
    @property
    def AGENT_DIR(self) -> str:  # noqa: N802
        """Get the absolute path to the agents directory."""
        return str(Path(__file__).parent.parent / "components" / "agents")

    # Instructions directory (computed from project structure)
    @property
    def INSTRUCTIONS_DIR(self) -> str:  # noqa: N802
        """Get the absolute path to the instructions templates directory."""
        return str(Path(__file__).parent.parent / "instructions" / "templates")

    # RAG configuration
    @property
    def rag(self) -> RagSettings:  # noqa: N802
        """Get RAG-specific configuration."""
        return RagSettings()

    @field_validator("LOG_LEVEL")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Accept any case: ``logging`` only knows the names in capitals."""
        level = value.strip().upper()
        if level not in logging.getLevelNamesMapping():
            raise ValueError(LOG_LEVEL_MESSAGE)
        return level

    @field_validator("LITELLM_API_BASE")
    @classmethod
    def normalize_litellm_api_base(cls, value: str) -> str:
        """Refuse an address no client can call and drop a trailing slash."""
        try:
            return str(HttpUrl(value)).rstrip("/")
        except ValidationError:
            # The address can hold credentials, which the original error quotes.
            raise ValueError(LITELLM_API_BASE_MESSAGE) from None

    @field_validator("LITELLM_API_KEY")
    @classmethod
    def normalize_litellm_api_key(cls, value: SecretStr | None) -> SecretStr | None:
        """Drop the whitespace a secret store can append to the key.

        An HTTP client refuses such a header with an error that quotes the key.
        """
        if value is None:
            return None
        key = value.get_secret_value().strip()
        if not (key.isascii() and key.isprintable()):
            raise ValueError(LITELLM_API_KEY_MESSAGE)
        return SecretStr(key)

    @field_validator("ADMIN_API_TOKEN")
    @classmethod
    def normalize_admin_api_token(cls, value: SecretStr | None) -> SecretStr | None:
        """Take a blank token for none: it would open the admin routes to anyone."""
        token = value.get_secret_value().strip() if value else ""
        return SecretStr(token) if token else None

    @model_validator(mode="after")
    def validate_rag_settings(self) -> Self:
        """Report a wrong RAG_ setting at start-up, not on the first request."""
        _ = self.rag
        return self


def load_settings() -> Settings:
    """Build the settings; an invalid one is reported without echoing any value."""
    try:
        return Settings()
    except ValidationError as error:
        raise ConfigurationError(
            message="Configuration validation failed",
            # A value can be a secret: say which setting is wrong, never what it holds.
            details={
                "pydantic_errors": error.errors(
                    include_input=False, include_context=False, include_url=False
                )
            },
        ) from error


# Singleton settings instance
settings = load_settings()
