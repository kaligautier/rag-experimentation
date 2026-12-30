"""The errors that a client can see, each with its code, HTTP status and message."""

from enum import Enum
from typing import ClassVar


class ErrorCode(Enum):
    """Error codes for application exceptions."""

    # Generic and input errors (1xxx)
    GENERIC_ERROR = 1000
    INVALID_INPUT = 1001
    CONFIGURATION_ERROR = 1002
    INSTRUCTION_ERROR = 1003
    UNSUPPORTED_DOCUMENT = 1004
    UNSAFE_FILENAME = 1005
    DOCUMENT_TOO_LARGE = 1006
    EMPTY_DOCUMENT = 1007
    DOCUMENT_NOT_FOUND = 1008
    DOCUMENT_NOT_INDEXED = 1009
    DUPLICATE_DOCUMENT = 1010
    DOCUMENT_CHANGED = 1011
    SOURCE_MISSING = 1012
    SOURCE_ALTERED = 1013
    SOURCE_UNREADABLE = 1014
    DOMAIN_NOT_FOUND = 1015
    DUPLICATE_DOMAIN = 1016
    DOMAIN_NOT_EMPTY = 1017

    # Access errors (2xxx)
    ADMIN_REQUIRED = 2001
    HOST_NOT_ALLOWED = 2002

    # External dependency errors (3xxx)
    EMBEDDING_ERROR = 3002
    EMBEDDING_UNAVAILABLE = 3003
    EMBEDDING_TIMEOUT = 3004

    # Storage errors (5xxx)
    EMBEDDING_SCHEMA_MISMATCH = 5001


class AppError(Exception):
    """An error that the API and the agent's tools can show: raise a subclass of it.

    Each subclass gives the code that a client reads, the HTTP status of the answer, and
    the message for when the one who raises it gives none.
    """

    error_code: ClassVar[ErrorCode] = ErrorCode.GENERIC_ERROR
    status_code: ClassVar[int] = 500
    default_message: ClassVar[str] = "An unexpected error occurred"

    def __init__(self, message: str | None = None, details: dict | None = None):
        self.message = message or self.default_message
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        """The code, the message and the details, for the logs."""
        detail_str = f", details={self.details}" if self.details else ""
        return f"[{self.error_code.name}] {self.message}{detail_str}"

    def to_dict(self) -> dict:
        """The body of the API's answer."""
        return {
            "error_code": self.error_code.name,
            "message": self.message,
            "details": self.details,
        }


class InvalidInputError(AppError, ValueError):
    """Raised when input validation fails."""

    error_code = ErrorCode.INVALID_INPUT
    status_code = 400
    default_message = "Invalid input provided"


class ConfigurationError(AppError):
    """Raised when configuration is invalid or missing."""

    error_code = ErrorCode.CONFIGURATION_ERROR
    status_code = 500
    default_message = "Configuration error"


class InstructionError(AppError):
    """Raised when instruction loading or rendering fails."""

    error_code = ErrorCode.INSTRUCTION_ERROR
    status_code = 500
    default_message = "Instruction loading or rendering failed"


# --- RAG errors ---
#
# Client-facing RAG errors also subclass ValueError so callers that predate the
# typed hierarchy (and tests using ``pytest.raises(ValueError)``) keep working.


class UnsupportedDocumentError(AppError, ValueError):
    """Raised when the MIME type or file extension is not Markdown."""

    error_code = ErrorCode.UNSUPPORTED_DOCUMENT
    status_code = 400
    default_message = (
        "Only Markdown (.md), images (.png, .jpg) and voice notes (.wav, .mp3) "
        "are supported"
    )


class UnsafeStoragePathError(AppError, ValueError):
    """A client-provided name or key would escape the configured storage root."""

    error_code = ErrorCode.UNSAFE_FILENAME
    status_code = 400
    default_message = "Uploaded filename must not contain a path"


class DocumentLimitError(AppError, ValueError):
    """The document exceeds a configured resource limit (bytes or chunks)."""

    error_code = ErrorCode.DOCUMENT_TOO_LARGE
    status_code = 413
    default_message = "Document exceeds a configured size limit"


class EmptyDocumentError(AppError, ValueError):
    """The document produced no indexable text."""

    error_code = ErrorCode.EMPTY_DOCUMENT
    status_code = 400
    default_message = "No text extracted from document"


class DocumentNotFoundError(AppError, ValueError):
    """Raised when a document ID does not exist."""

    error_code = ErrorCode.DOCUMENT_NOT_FOUND
    status_code = 404
    default_message = "Document not found"


class EmbeddingError(AppError, ValueError):
    """The embedding provider returned an unusable response."""

    error_code = ErrorCode.EMBEDDING_ERROR
    status_code = 502
    default_message = "Embedding provider returned an invalid response"


class EmbeddingUnavailableError(AppError):
    """The embedding provider cannot be reached or is overloaded; a retry may work."""

    error_code = ErrorCode.EMBEDDING_UNAVAILABLE
    status_code = 503
    default_message = "Embedding provider is unavailable; retry later"


class EmbeddingTimeoutError(AppError):
    """The embedding provider did not answer within the request timeout."""

    error_code = ErrorCode.EMBEDDING_TIMEOUT
    status_code = 504
    default_message = "Embedding provider did not answer in time"


class EmbeddingSchemaMismatchError(AppError, RuntimeError):
    """Stored vectors must be migrated before embedding operations can run."""

    error_code = ErrorCode.EMBEDDING_SCHEMA_MISMATCH
    status_code = 503
    default_message = (
        "Stored vectors must be migrated before embedding operations can run"
    )


class DocumentNotIndexedError(AppError):
    """An existing document needs forced reindexing before it can be reused."""

    error_code = ErrorCode.DOCUMENT_NOT_INDEXED
    status_code = 409
    default_message = "Document exists but is not indexed; retry with force=true"


class DuplicateDocumentError(AppError):
    """The new content of a document is already the content of another one."""

    error_code = ErrorCode.DUPLICATE_DOCUMENT
    status_code = 409
    default_message = "Another document already holds this content"


class DocumentChangedError(AppError):
    """Another request replaced the document while this one was embedding."""

    error_code = ErrorCode.DOCUMENT_CHANGED
    status_code = 409
    default_message = "The document was changed by another request meanwhile; retry"


class SourceMissingError(AppError):
    """The original of a document is not in the storage, or was never recorded."""

    error_code = ErrorCode.SOURCE_MISSING
    status_code = 409
    default_message = "The original file is missing; upload it again with force=true"


class SourceAlteredError(AppError):
    """The stored original does not have the hash of the indexed content."""

    error_code = ErrorCode.SOURCE_ALTERED
    status_code = 409
    default_message = (
        "The stored original is no longer the file that was indexed; upload the right "
        "file again with force=true"
    )


class SourceUnreadableError(AppError):
    """The original of a document is stored, but reading it fails."""

    error_code = ErrorCode.SOURCE_UNREADABLE
    status_code = 500
    default_message = (
        "The original file cannot be read; check its permissions in RAG_STORAGE_PATH"
    )


class DomainNotFoundError(AppError):
    """A request names a domain that nobody created."""

    error_code = ErrorCode.DOMAIN_NOT_FOUND
    status_code = 404
    default_message = "This domain does not exist"


class DuplicateDomainError(AppError):
    """The domain to create exists already."""

    error_code = ErrorCode.DUPLICATE_DOMAIN
    status_code = 409
    default_message = "This domain already exists"


class DomainNotEmptyError(AppError):
    """The domain to delete still has documents."""

    error_code = ErrorCode.DOMAIN_NOT_EMPTY
    status_code = 409
    default_message = "This domain still has documents; delete them or move them first"


# --- Access errors ---


class AdminRequiredError(AppError):
    """The request does not carry the admin token, or none is configured."""

    error_code = ErrorCode.ADMIN_REQUIRED
    status_code = 403
    default_message = "This route needs the admin token in the X-Admin-Token header"


class HostNotAllowedError(AppError):
    """The request is addressed to a host name that is not one of this API."""

    error_code = ErrorCode.HOST_NOT_ALLOWED
    status_code = 403
    default_message = (
        "The API does not answer to this host name; add it to ALLOWED_HOSTS if it is "
        "one of its names"
    )
