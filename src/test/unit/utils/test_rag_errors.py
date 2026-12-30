import pytest

from app.utils.error import (
    AdminRequiredError,
    AppError,
    DocumentChangedError,
    DocumentLimitError,
    DocumentNotFoundError,
    DomainNotEmptyError,
    DomainNotFoundError,
    DuplicateDocumentError,
    DuplicateDomainError,
    EmbeddingError,
    EmbeddingSchemaMismatchError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    EmptyDocumentError,
    ErrorCode,
    HostNotAllowedError,
    SourceAlteredError,
    SourceMissingError,
    SourceUnreadableError,
    UnsafeStoragePathError,
    UnsupportedDocumentError,
)


@pytest.mark.parametrize(
    ("error", "code", "status"),
    [
        (UnsupportedDocumentError(), ErrorCode.UNSUPPORTED_DOCUMENT, 400),
        (UnsafeStoragePathError(), ErrorCode.UNSAFE_FILENAME, 400),
        (DocumentLimitError(), ErrorCode.DOCUMENT_TOO_LARGE, 413),
        (EmptyDocumentError(), ErrorCode.EMPTY_DOCUMENT, 400),
        (DocumentNotFoundError(), ErrorCode.DOCUMENT_NOT_FOUND, 404),
        (DuplicateDocumentError(), ErrorCode.DUPLICATE_DOCUMENT, 409),
        (DocumentChangedError(), ErrorCode.DOCUMENT_CHANGED, 409),
        (SourceMissingError(), ErrorCode.SOURCE_MISSING, 409),
        (SourceAlteredError(), ErrorCode.SOURCE_ALTERED, 409),
        (SourceUnreadableError(), ErrorCode.SOURCE_UNREADABLE, 500),
        (DomainNotFoundError(), ErrorCode.DOMAIN_NOT_FOUND, 404),
        (DuplicateDomainError(), ErrorCode.DUPLICATE_DOMAIN, 409),
        (DomainNotEmptyError(), ErrorCode.DOMAIN_NOT_EMPTY, 409),
        (AdminRequiredError(), ErrorCode.ADMIN_REQUIRED, 403),
        (HostNotAllowedError(), ErrorCode.HOST_NOT_ALLOWED, 403),
        (EmbeddingError(), ErrorCode.EMBEDDING_ERROR, 502),
        (EmbeddingUnavailableError(), ErrorCode.EMBEDDING_UNAVAILABLE, 503),
        (EmbeddingTimeoutError(), ErrorCode.EMBEDDING_TIMEOUT, 504),
        (EmbeddingSchemaMismatchError(), ErrorCode.EMBEDDING_SCHEMA_MISMATCH, 503),
    ],
)
def should_map_rag_errors_to_codes_and_http_status(error, code, status):
    assert isinstance(error, AppError)
    assert error.error_code is code
    assert error.status_code == status
    assert error.message


def should_stay_catchable_as_legacy_builtin_exceptions():
    with pytest.raises(ValueError, match="filename"):
        raise UnsafeStoragePathError("bad filename")
    with pytest.raises(RuntimeError):
        raise EmbeddingSchemaMismatchError()


def should_carry_structured_details():
    error = DocumentLimitError("too big", details={"limit_bytes": 10})
    assert error.details == {"limit_bytes": 10}
    assert str(error) == "[DOCUMENT_TOO_LARGE] too big, details={'limit_bytes': 10}"
