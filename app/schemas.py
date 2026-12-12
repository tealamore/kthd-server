"""Request bodies from CONTRACT.md.

Validated in strict JSON mode: wrong types (e.g. "true" for a boolean, or a
number for a timestamp) are rejected rather than converted. Unknown extra
fields are ignored, so a newer app version doesn't get its requests dropped.
"""
from datetime import timezone
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field


def _to_utc(dt):
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError:
        # e.g. "0001-01-01T00:00:00+05:00" is before the earliest UTC datetime Python has.
        raise ValueError("timestamp is out of range") from None


# ISO 8601 with a timezone (e.g. "2026-10-21T12:00:00Z"), normalized to UTC.
UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]
DeviceId = Annotated[str, Field(min_length=1, max_length=128)]


class _Base(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")


class ConsentIn(_Base):
    device_id: DeviceId
    consented: bool
    consent_time_utc: UtcDatetime
