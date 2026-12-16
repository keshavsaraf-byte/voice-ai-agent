from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from backend.config import APP_TIMEZONE


def get_current_datetime() -> str:
    """Return the current local date/time and UTC timestamp."""
    local_now = datetime.now(ZoneInfo(APP_TIMEZONE))
    utc_now = datetime.now(timezone.utc)
    return (
        f"Local date and time: {local_now.strftime('%A, %B %d, %Y at %I:%M %p %Z')}\n"
        f"ISO UTC: {utc_now.isoformat(timespec='seconds')}"
    )
