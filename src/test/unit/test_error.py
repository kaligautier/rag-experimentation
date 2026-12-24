"""The tables of the error module stay complete."""

from app.utils.error import HTTP_STATUS_CODES, ErrorCode


def should_map_every_error_code_to_a_status():
    """AppError falls back to 500, which would hide a missing status."""
    assert set(HTTP_STATUS_CODES) == set(ErrorCode)
