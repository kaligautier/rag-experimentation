"""Time service - Business logic for time operations."""

import logging
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.utils.error import InvalidInputError

logger = logging.getLogger(__name__)


class TimeClient:
    """Time client for time-related operations."""

    def get_current_time_info(self, timezone_name: str | None = None) -> dict:
        """
        Get the current time in a timezone.

        Args:
            timezone_name: IANA name (e.g., "America/New_York"); UTC when left out

        Returns:
            dict: Current time information

        Raises:
            InvalidInputError: No timezone has this name.
        """
        name = timezone_name or "UTC"
        logger.debug(f"Getting current time for timezone: {name}")
        now = datetime.now(_find_timezone(name))

        return {
            "timezone": name,
            "timestamp": now.isoformat(),
            "unix_timestamp": int(now.timestamp()),
            "formatted": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }


def _find_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    # ValueError: the name looks like a path. OSError: it is a folder of the
    # timezone data, such as "America". TypeError: the model sent a list or a number.
    except (ZoneInfoNotFoundError, ValueError, OSError, TypeError) as error:
        raise InvalidInputError(
            f"Unknown timezone: {name}", details={"timezone": name}
        ) from error


# Singleton instance for convenience
time_client = TimeClient()
