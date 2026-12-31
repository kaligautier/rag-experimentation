"""Unit tests for error handling module."""

import pytest

from app.utils.error import (
    AppError,
    ConfigurationError,
    DocumentNotFoundError,
    ErrorCode,
    InstructionError,
    InvalidInputError,
)


def should_give_each_code_to_one_class_with_its_status_and_message():
    """An attribute left out would be inherited: a 500 with a generic message."""
    errors = AppError.__subclasses__()

    for error in errors:
        assert {"error_code", "status_code", "default_message"} <= vars(error).keys()
        assert 400 <= error.status_code < 600
        assert error.default_message
    codes = [AppError.error_code, *(error.error_code for error in errors)]
    assert len(codes) == len(set(codes))
    assert set(codes) == set(ErrorCode)


def should_be_an_unexpected_failure_without_a_class_of_its_own():
    error = AppError()

    assert (error.error_code, error.status_code) == (ErrorCode.GENERIC_ERROR, 500)
    assert error.message == "An unexpected error occurred"


@pytest.mark.parametrize(
    ("error", "code", "status"),
    [
        (InvalidInputError, ErrorCode.INVALID_INPUT, 400),
        (ConfigurationError, ErrorCode.CONFIGURATION_ERROR, 500),
        (InstructionError, ErrorCode.INSTRUCTION_ERROR, 500),
    ],
)
def should_map_an_error_to_its_code_and_http_status(error, code, status):
    raised = error("Bad input")

    assert (raised.error_code, raised.status_code) == (code, status)
    assert (raised.message, raised.details) == ("Bad input", {})


def should_use_the_message_of_the_class_when_none_is_given():
    error = DocumentNotFoundError(details={"document_id": "42"})

    assert error.message == "Document not found"
    assert str(error) == (
        "[DOCUMENT_NOT_FOUND] Document not found, details={'document_id': '42'}"
    )


def should_name_the_code_alone_in_the_logs_without_details():
    assert str(InvalidInputError("Bad input")) == "[INVALID_INPUT] Bad input"


def should_give_the_body_of_the_answer():
    error = InvalidInputError("Bad input", {"field": "email"})

    assert error.to_dict() == {
        "error_code": "INVALID_INPUT",
        "message": "Bad input",
        "details": {"field": "email"},
    }
