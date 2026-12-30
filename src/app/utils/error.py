"""Error handling with structured exceptions and HTTP status mapping."""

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
    TOOL_EXECUTION_ERROR = 3001
    EMBEDDING_ERROR = 3002
    EMBEDDING_UNAVAILABLE = 3003
    EMBEDDING_TIMEOUT = 3004

    # Storage errors (5xxx)
    EMBEDDING_SCHEMA_MISMATCH = 5001


HTTP_STATUS_CODES = {
    ErrorCode.GENERIC_ERROR: 500,
    ErrorCode.INVALID_INPUT: 400,
    ErrorCode.CONFIGURATION_ERROR: 500,
    ErrorCode.INSTRUCTION_ERROR: 500,
    ErrorCode.UNSUPPORTED_DOCUMENT: 400,
    ErrorCode.UNSAFE_FILENAME: 400,
    ErrorCode.DOCUMENT_TOO_LARGE: 413,
    ErrorCode.EMPTY_DOCUMENT: 400,
    ErrorCode.DOCUMENT_NOT_FOUND: 404,
    ErrorCode.DOCUMENT_NOT_INDEXED: 409,
    ErrorCode.DUPLICATE_DOCUMENT: 409,
    ErrorCode.DOCUMENT_CHANGED: 409,
    ErrorCode.SOURCE_MISSING: 409,
    ErrorCode.SOURCE_ALTERED: 409,
    ErrorCode.SOURCE_UNREADABLE: 500,
    ErrorCode.DOMAIN_NOT_FOUND: 404,
    ErrorCode.DUPLICATE_DOMAIN: 409,
    ErrorCode.DOMAIN_NOT_EMPTY: 409,
    ErrorCode.ADMIN_REQUIRED: 403,
    ErrorCode.HOST_NOT_ALLOWED: 403,
    ErrorCode.TOOL_EXECUTION_ERROR: 502,
    ErrorCode.EMBEDDING_ERROR: 502,
    ErrorCode.EMBEDDING_UNAVAILABLE: 503,
    ErrorCode.EMBEDDING_TIMEOUT: 504,
    ErrorCode.EMBEDDING_SCHEMA_MISMATCH: 503,
}


ERROR_MESSAGES = {
    ErrorCode.GENERIC_ERROR: "An unexpected error occurred",
    ErrorCode.INVALID_INPUT: "Invalid input provided",
    ErrorCode.CONFIGURATION_ERROR: "Configuration error",
    ErrorCode.INSTRUCTION_ERROR: "Instruction loading or rendering failed",
    ErrorCode.UNSUPPORTED_DOCUMENT: (
        "Only Markdown (.md), images (.png, .jpg) and voice notes (.wav, .mp3) "
        "are supported"
    ),
    ErrorCode.UNSAFE_FILENAME: "Uploaded filename must not contain a path",
    ErrorCode.DOCUMENT_TOO_LARGE: "Document exceeds a configured size limit",
    ErrorCode.EMPTY_DOCUMENT: "No text extracted from document",
    ErrorCode.DOCUMENT_NOT_FOUND: "Document not found",
    ErrorCode.DOCUMENT_NOT_INDEXED: (
        "Document exists but is not indexed; retry with force=true"
    ),
    ErrorCode.DUPLICATE_DOCUMENT: "Another document already holds this content",
    ErrorCode.DOCUMENT_CHANGED: (
        "The document was changed by another request meanwhile; retry"
    ),
    ErrorCode.SOURCE_MISSING: (
        "The original file is missing; upload it again with force=true"
    ),
    ErrorCode.SOURCE_ALTERED: (
        "The stored original is no longer the file that was indexed; upload the right "
        "file again with force=true"
    ),
    ErrorCode.SOURCE_UNREADABLE: (
        "The original file cannot be read; check its permissions in RAG_STORAGE_PATH"
    ),
    ErrorCode.DOMAIN_NOT_FOUND: "This domain does not exist",
    ErrorCode.DUPLICATE_DOMAIN: "This domain already exists",
    ErrorCode.DOMAIN_NOT_EMPTY: (
        "This domain still has documents; delete them or move them first"
    ),
    ErrorCode.ADMIN_REQUIRED: (
        "This route needs the admin token in the X-Admin-Token header"
    ),
    ErrorCode.HOST_NOT_ALLOWED: (
        "The API does not answer to this host name; add it to ALLOWED_HOSTS if it is "
        "one of its names"
    ),
    ErrorCode.TOOL_EXECUTION_ERROR: "Tool execution failed",
    ErrorCode.EMBEDDING_ERROR: "Embedding provider returned an invalid response",
    ErrorCode.EMBEDDING_UNAVAILABLE: "Embedding provider is unavailable; retry later",
    ErrorCode.EMBEDDING_TIMEOUT: "Embedding provider did not answer in time",
    ErrorCode.EMBEDDING_SCHEMA_MISMATCH: (
        "Stored vectors must be migrated before embedding operations can run"
    ),
}


class AppError(Exception):
    """
    Base application error with automatic HTTP status mapping.

    Attributes:
        error_code: ErrorCode enum value
        message: Human-readable error message
        details: Optional dictionary with error context
        status_code: HTTP status code (automatically mapped)
    """

    def __init__(
        self,
        error_code: ErrorCode,
        message: str | None = None,
        details: dict | None = None,
    ):
        self.error_code = error_code
        self.status_code = HTTP_STATUS_CODES.get(error_code, 500)
        self.message = message or ERROR_MESSAGES.get(error_code, "An error occurred")
        self.details = details or {}

        super().__init__(self.message)

    def __str__(self):
        """String representation with error code and details."""
        detail_str = f", details={self.details}" if self.details else ""
        return f"[{self.error_code.name}] {self.message}{detail_str}"

    def to_dict(self):
        """Convert exception to dictionary for API responses."""
        return {
            "error_code": self.error_code.name,
            "message": self.message,
            "status_code": self.status_code,
            "details": self.details,
        }


class _CodedError(AppError):
    """An error whose class decides its code: raise it with a message and details."""

    code: ClassVar[ErrorCode]

    def __init__(self, message: str | None = None, details: dict | None = None):
        super().__init__(self.code, message, details)


class InvalidInputError(_CodedError, ValueError):
    """Raised when input validation fails."""

    code = ErrorCode.INVALID_INPUT


class ConfigurationError(_CodedError):
    """Raised when configuration is invalid or missing."""

    code = ErrorCode.CONFIGURATION_ERROR


class InstructionError(_CodedError):
    """Raised when instruction loading or rendering fails."""

    code = ErrorCode.INSTRUCTION_ERROR


class ToolExecutionError(_CodedError):
    """Raised when tool execution fails."""

    code = ErrorCode.TOOL_EXECUTION_ERROR


# --- RAG errors ---
#
# Client-facing RAG errors also subclass ValueError so callers that predate the
# typed hierarchy (and tests using ``pytest.raises(ValueError)``) keep working.


class UnsupportedDocumentError(_CodedError, ValueError):
    """Raised when the MIME type or file extension is not Markdown."""

    code = ErrorCode.UNSUPPORTED_DOCUMENT


class UnsafeStoragePathError(_CodedError, ValueError):
    """A client-provided name or key would escape the configured storage root."""

    code = ErrorCode.UNSAFE_FILENAME


class DocumentLimitError(_CodedError, ValueError):
    """The document exceeds a configured resource limit (bytes or chunks)."""

    code = ErrorCode.DOCUMENT_TOO_LARGE


class EmptyDocumentError(_CodedError, ValueError):
    """The document produced no indexable text."""

    code = ErrorCode.EMPTY_DOCUMENT


class DocumentNotFoundError(_CodedError, ValueError):
    """Raised when a document ID does not exist."""

    code = ErrorCode.DOCUMENT_NOT_FOUND


class EmbeddingError(_CodedError, ValueError):
    """The embedding provider returned an unusable response."""

    code = ErrorCode.EMBEDDING_ERROR


class EmbeddingUnavailableError(_CodedError):
    """The embedding provider cannot be reached or is overloaded; a retry may work."""

    code = ErrorCode.EMBEDDING_UNAVAILABLE


class EmbeddingTimeoutError(_CodedError):
    """The embedding provider did not answer within the request timeout."""

    code = ErrorCode.EMBEDDING_TIMEOUT


class EmbeddingSchemaMismatchError(_CodedError, RuntimeError):
    """Stored vectors must be migrated before embedding operations can run."""

    code = ErrorCode.EMBEDDING_SCHEMA_MISMATCH


class DocumentNotIndexedError(_CodedError):
    """An existing document needs forced reindexing before it can be reused."""

    code = ErrorCode.DOCUMENT_NOT_INDEXED


class DuplicateDocumentError(_CodedError):
    """The new content of a document is already the content of another one."""

    code = ErrorCode.DUPLICATE_DOCUMENT


class DocumentChangedError(_CodedError):
    """Another request replaced the document while this one was embedding."""

    code = ErrorCode.DOCUMENT_CHANGED


class SourceMissingError(_CodedError):
    """The original of a document is not in the storage, or was never recorded."""

    code = ErrorCode.SOURCE_MISSING


class SourceAlteredError(_CodedError):
    """The stored original does not have the hash of the indexed content."""

    code = ErrorCode.SOURCE_ALTERED


class SourceUnreadableError(_CodedError):
    """The original of a document is stored, but reading it fails."""

    code = ErrorCode.SOURCE_UNREADABLE


class DomainNotFoundError(_CodedError):
    """A request names a domain that nobody created."""

    code = ErrorCode.DOMAIN_NOT_FOUND


class DuplicateDomainError(_CodedError):
    """The domain to create exists already."""

    code = ErrorCode.DUPLICATE_DOMAIN


class DomainNotEmptyError(_CodedError):
    """The domain to delete still has documents."""

    code = ErrorCode.DOMAIN_NOT_EMPTY


# --- Access errors ---


class AdminRequiredError(_CodedError):
    """The request does not carry the admin token, or none is configured."""

    code = ErrorCode.ADMIN_REQUIRED


class HostNotAllowedError(_CodedError):
    """The request is addressed to a host name that is not one of this API."""

    code = ErrorCode.HOST_NOT_ALLOWED
