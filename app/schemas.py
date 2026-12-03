"""Request bodies from CONTRACT.md.

Validated in strict JSON mode: wrong types (e.g. "true" for a boolean, or a
number for a timestamp) are rejected rather than converted. Unknown extra
fields are ignored, so a newer app version doesn't get its requests dropped.
"""
from datetime import timezone
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field

# ISO 8601 with a timezone (e.g. "2026-10-21T12:00:00Z"), normalized to UTC.
UtcDatetime = Annotated[AwareDatetime, AfterValidator(lambda dt: dt.astimezone(timezone.utc))]
DeviceId = Annotated[str, Field(min_length=1, max_length=128)]


class _Base(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")


class ConsentIn(_Base):
    device_id: DeviceId
    consented: bool
    consent_time_utc: UtcDatetime


class DecisionIn(_Base):
    context_id: Annotated[str, Field(min_length=1, max_length=128)]
    task_id: int
    device_id: DeviceId
    app_type: Annotated[str, Field(max_length=128)]  # unknown values encode as all zeros
    continuous_duration: Annotated[int, Field(ge=0)]
    focused_task: bool
    switch_count: Annotated[int, Field(ge=0)]
    timestamp: Annotated[int, Field(ge=0)]          # epoch milliseconds
