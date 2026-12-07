from datetime import datetime, timezone


def get_current_datetime() -> str:
    """Return the current local date/time and UTC timestamp."""
    local_now = datetime.now().astimezone()
    utc_now = datetime.now(timezone.utc)
    return (
        f"Local date and time: {local_now.strftime('%A, %B %d, %Y at %I:%M %p %Z')}\n"
        f"ISO UTC: {utc_now.isoformat(timespec='seconds')}"
    )
