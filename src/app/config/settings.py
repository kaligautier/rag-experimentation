"""Application configuration using Pydantic BaseSettings."""

import os
from pathlib import Path
from typing import Literal, Self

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
LITELLM_MODEL_ADDRESS_MESSAGE = (
    "LITELLM_MODEL needs LITELLM_API_BASE for an openai/ model or with "
    "LITELLM_API_KEY; to call OpenAI itself, set it to https://api.openai.com/v1"
)
# LiteLLM serves these from `global` whatever the location it is given.
VERTEX_GLOBAL_ONLY_MODELS = frozenset({"vertex_ai/google/gemma-4-26b-a4b-it-maas"})
VERTEX_GLOBAL_ONLY_MESSAGE = (
    "This LITELLM_MODEL is only served from GOOGLE_CLOUD_LOCATION=global; keep the "
    "embeddings in a region with RAG_EMBEDDING_LOCATION"
)
LITELLM_EMBEDDINGS_PROXY_MESSAGE = (
    "RAG_EMBEDDING_PROVIDER=litellm needs LITELLM_API_BASE"
)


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
    DB_SCHEMA: str = Field(
        default="",
        pattern=r"^([a-z_][a-z0-9_]{0,62})?$",
        description="PostgreSQL schema of the RAG tables, one per embedding model when "
        "several share a database; empty keeps the search path of the connection",
    )

    EMBEDDING_PROVIDER: Literal["vertex", "litellm"] = Field(
        default="vertex",
        description="'vertex' for Gemini on Vertex AI, 'litellm' for a model served "
        "by the LiteLLM proxy at LITELLM_API_BASE",
    )
    EMBEDDING_MODEL: str = Field(
        default="gemini-embedding-001",
        description="Embedding model name sent to the provider and stored with chunks",
    )
    EMBEDDING_QUERY_PREFIX: str = Field(
        default="",
        description="Text put before a question, for a LiteLLM model trained with one "
        "(EmbeddingGemma: 'task: search result | query: ')",
    )
    EMBEDDING_DOCUMENT_PREFIX: str = Field(
        default="",
        description="Text put before a chunk, for a LiteLLM model trained with one "
        "(EmbeddingGemma: 'title: none | text: ')",
    )
    EMBEDDING_DIMENSIONS: int = Field(
        default=3072,
        ge=128,
        le=3072,
        description="Output dimension; re-embed all documents when changing it",
    )
    EMBEDDING_LOCATION: str = Field(
        default="",
        description="Vertex AI region; defaults to GOOGLE_CLOUD_LOCATION",
    )
    EMBEDDING_BATCH_SIZE: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Texts embedded together: concurrent single-text requests on "
        "Vertex AI, one request on LiteLLM",
    )

    CHUNK_SIZE: int = Field(
        default=1200,
        ge=1,
        description="Maximum searchable leaf size in tokens (LlamaIndex tokenizer)",
    )
    CHUNK_OVERLAP: int = Field(
        default=200,
        ge=0,
        description="Token overlap when subdividing a long Markdown section",
    )
    MIN_CHUNK_SIZE: int = Field(
        default=200,
        ge=1,
        description="Minimum chunk size (smaller chunks are merged)",
    )
    MAX_CHUNKS_PER_DOC: int = Field(
        default=2000,
        ge=1,
        description="Maximum number of chunks per document",
    )

    # Retrieval configuration
    TOP_K: int = Field(
        default=5,
        description="Number of top results to return in search",
    )
    SIMILARITY_THRESHOLD: float = Field(
        default=0.0,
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
        description="Storage backend: 'local' or 'gcs'",
    )
    STORAGE_PATH: str = Field(
        default="/tmp/rag_storage",
        description="Local file storage path (used if STORAGE_TYPE='local')",
    )
    STORAGE_BUCKET_NAME: str = Field(
        default="",
        description="GCS bucket name (used if STORAGE_TYPE='gcs')",
    )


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
        default="ADK Agent Template",
        description="Application name displayed in API documentation",
    )
    APP_DESCRIPTION: str = Field(
        default="Production-ready ADK agent template with best practices",
        description="Application description for API documentation",
    )
    APP_VERSION: str = Field(
        default="0.1.0",
        description="Application version",
    )
    PROJECT_NAME: str = Field(
        default="adk-agent-template",
        description="Project identifier used in paths and naming",
    )

    # Server configuration
    HOST: str = Field(
        default="0.0.0.0",
        description="Server host address (0.0.0.0 for all interfaces)",
    )
    PORT: int = Field(
        default=8000,
        description="Server port",
    )
    DEBUG: bool = Field(
        default=False,
        description="Enable debug mode (disable in production)",
    )

    # Logging configuration
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )

    # Agent configuration
    AGENT_NAME: str = Field(
        default="template_agent",
        description="Primary agent name",
    )
    MODEL: str = Field(
        default="gemini-4-hydrogen",
        description="AI model to use for the agent",
    )
    LITELLM_MODEL: str = Field(
        default="",
        description="LiteLLM model id for the agent (openai/<name> on a proxy, "
        "vertex_ai/<name> on Vertex AI); empty keeps MODEL on ADK's Gemini connector",
    )
    LITELLM_API_BASE: str = Field(
        default="",
        description="Base URL of the LiteLLM proxy, or of any OpenAI-compatible "
        "server (e.g. http://127.0.0.1:4000/v1), for LITELLM_MODEL and for "
        "RAG_EMBEDDING_PROVIDER=litellm; vertex_ai/ models never use it, openai/ "
        "models require it",
    )
    LITELLM_API_KEY: SecretStr | None = Field(
        default=None,
        description="Key for LITELLM_API_BASE when it asks for one; read it from a "
        "secret store, never from a file",
    )
    EVAL_MODEL: str = Field(
        default="gemini-3.1-pro-preview",
        description="Independent Vertex AI judge for RAG correctness evaluation",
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

    # Google Cloud Platform configuration (required for Vertex AI)
    GOOGLE_GENAI_USE_VERTEXAI: bool = Field(
        description="Enable Vertex AI for Google Generative AI (required)",
    )
    GOOGLE_CLOUD_PROJECT: str = Field(
        description="GCP project ID (required)",
    )
    GOOGLE_CLOUD_LOCATION: str = Field(
        description="GCP region (e.g., us-central1, europe-west1)",
    )

    # Session management
    USER_ID: str = Field(
        default="api_user",
        description="Default user ID for session management",
    )

    # RAG configuration
    @property
    def rag(self) -> RagSettings:  # noqa: N802
        """Get RAG-specific configuration."""
        return RagSettings()

    @field_validator("LITELLM_API_BASE")
    @classmethod
    def normalize_litellm_api_base(cls, value: str) -> str:
        """Refuse an address no client can call and drop a trailing slash."""
        if not value:
            return value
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

    @model_validator(mode="after")
    def require_proxy_for_litellm_embeddings(self) -> Self:
        """Fail at start-up, not on the first embedding, when the proxy is missing."""
        if self.rag.EMBEDDING_PROVIDER == "litellm" and not self.LITELLM_API_BASE:
            raise ValueError(LITELLM_EMBEDDINGS_PROXY_MESSAGE)
        return self

    @model_validator(mode="after")
    def refuse_a_region_litellm_would_ignore(self) -> Self:
        """Never send data to `global` when the settings name a region."""
        if (
            self.LITELLM_MODEL in VERTEX_GLOBAL_ONLY_MODELS
            and self.GOOGLE_CLOUD_LOCATION != "global"
        ):
            raise ValueError(VERTEX_GLOBAL_ONLY_MESSAGE)
        return self

    @model_validator(mode="after")
    def require_address_for_litellm_model(self) -> Self:
        """Never fall back to api.openai.com because the address is missing."""
        if self.LITELLM_API_BASE or self.LITELLM_MODEL.startswith("vertex_ai/"):
            return self
        if self.LITELLM_MODEL.startswith("openai/") or (
            self.LITELLM_MODEL and self.LITELLM_API_KEY
        ):
            raise ValueError(LITELLM_MODEL_ADDRESS_MESSAGE)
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
