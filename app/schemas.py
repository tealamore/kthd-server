"""Request bodies from CONTRACT.md.

Validated in strict JSON mode: wrong types (e.g. "true" for a boolean, or a
number for a timestamp) are rejected rather than converted. Unknown extra
fields are ignored, so a newer app version doesn't get its requests dropped.
"""
from datetime import timezone
from typing import Annotated, Literal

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


ContextId = Annotated[str, Field(min_length=1, max_length=128)]


class DecisionIn(_Base):
    context_id: ContextId
    task_id: int
    device_id: DeviceId
    app_type: Annotated[str, Field(max_length=128)]  # unknown values encode as all zeros
    continuous_duration: Annotated[int, Field(ge=0)]
    focused_task: bool
    switch_count: Annotated[int, Field(ge=0)]
    timestamp: Annotated[int, Field(ge=0)]          # epoch milliseconds


class RewardFields(_Base):
    """The reward observation, as in /reward and a /bandit/sync observation's `reward`."""
    screen_locked: bool
    app_closed: bool
    time_to_close: int                              # seconds, 0-300; clamped when computing R
    window_started_at: Annotated[int, Field(ge=0)]  # epoch milliseconds
    window_recovered: bool


class RewardIn(RewardFields):
    device_id: DeviceId
    context_id: ContextId
    task_id: int
    notification_shown: bool | None                 # required, but may be null


class DeleteParticipantIn(_Base):
    device_id: DeviceId


class ObservationDecision(_Base):
    """A /bandit/sync observation's `decision`."""
    source: Literal["local", "backend"]
    notify: bool
    probability: Annotated[float, Field(ge=0, le=1)]
    global_version: int | None
    participant_version: int | None
    policy_version: int | None
    notification_shown: bool | None


class ObservationIn(_Base):
    """One pending observation in a /bandit/sync request."""
    context_id: ContextId
    task_id: int
    app_type: Annotated[str, Field(max_length=128)]
    continuous_duration: Annotated[int, Field(ge=0)]
    focused_task: bool
    switch_count: Annotated[int, Field(ge=0)]
    timestamp: Annotated[int, Field(ge=0)]
    decision: ObservationDecision
    reward: RewardFields | None


class LocalBanditIn(_Base):
    base_version: int
    precision: list[list[float]]
    eta: list[float]


class LocalBanditsIn(_Base):
    policy_version: int
    global_: LocalBanditIn | None = Field(alias="global")
    participant: LocalBanditIn | None


class BanditSyncIn(_Base):
    device_id: DeviceId
    # At most 2,000 per request (study design decision, December 2026). A 2-week study produces
    # at most about 4,000 observations per phone, and 2,000 typical ones are about 940 KB, under
    # the 1 MiB request limit, so a sync never gets 413. The phone sends a bigger backlog in
    # batches of the 2,000 oldest. See CONTRACT.md, *Sync Bandits*.
    observations: Annotated[list[ObservationIn], Field(max_length=2000)]
    local_bandits: LocalBanditsIn | None
