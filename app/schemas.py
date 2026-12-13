"""Request bodies from CONTRACT.md.

Validated in strict JSON mode: wrong types (e.g. "true" for a boolean, or a
number for a timestamp) are rejected rather than converted. Unknown extra
fields are ignored, so a newer app version doesn't get its requests dropped.
"""
from datetime import timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator


def _to_utc(dt):
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError:
        # e.g. "0001-01-01T00:00:00+05:00" is before the earliest UTC datetime Python has.
        raise ValueError("timestamp is out of range") from None


# ISO 8601 with a timezone (e.g. "2026-10-21T12:00:00Z"), normalized to UTC.
UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]
DeviceId = Annotated[str, Field(min_length=1, max_length=128)]

# Integers SQLite can store (64-bit signed). Anything bigger would crash the insert with a 500.
Int64 = Annotated[int, Field(ge=-2 ** 63, le=2 ** 63 - 1)]
Count = Annotated[int, Field(ge=0, le=2 ** 63 - 1)]


class _Base(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")


class ConsentIn(_Base):
    device_id: DeviceId
    consented: bool
    consent_time_utc: UtcDatetime


ContextId = Annotated[str, Field(min_length=1, max_length=128)]


class DecisionIn(_Base):
    context_id: ContextId
    task_id: Int64
    device_id: DeviceId
    app_type: Annotated[str, Field(max_length=128)]  # unknown values encode as all zeros
    continuous_duration: Count
    focused_task: bool
    switch_count: Count
    timestamp: Count                                # epoch milliseconds


class RewardFields(_Base):
    """The reward observation, as in /reward and a /bandit/sync observation's `reward`."""
    screen_locked: bool
    app_closed: bool
    time_to_close: Int64                            # seconds, 0-300; clamped when computing R
    window_started_at: Count                        # epoch milliseconds
    window_recovered: bool


class RewardIn(RewardFields):
    device_id: DeviceId
    context_id: ContextId
    task_id: Int64
    notification_shown: bool | None                 # required, but may be null


class DeleteParticipantIn(_Base):
    device_id: DeviceId


class ObservationDecision(_Base):
    """A /bandit/sync observation's `decision`."""
    source: Literal["local", "backend"]
    notify: bool
    probability: Annotated[float, Field(ge=0, le=1)]
    global_version: Int64 | None
    participant_version: Int64 | None
    policy_version: Int64 | None
    notification_shown: bool | None


class ObservationIn(_Base):
    """One pending observation in a /bandit/sync request."""
    context_id: ContextId
    task_id: Int64
    app_type: Annotated[str, Field(max_length=128)]
    continuous_duration: Count
    focused_task: bool
    switch_count: Count
    timestamp: Count
    decision: ObservationDecision
    reward: RewardFields | None


class LocalBanditIn(_Base):
    base_version: Int64
    precision: list[list[float]]
    eta: list[float]


class LocalBanditsIn(_Base):
    policy_version: Int64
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


AppCategory = Annotated[str, Field(min_length=1, max_length=64)]


class TaskIn(_Base):
    """Body of POST /task: one completed task."""
    device_id: DeviceId
    task_id: Int64
    task_name: Annotated[str, Field(max_length=500)]  # free text, as the participant typed it
    focused_task: bool
    started_at: Count                               # epoch milliseconds
    completed_at: Count                             # epoch milliseconds
    # Seconds each app category was in front during the task (KTHD and the home screen left out).
    # Android has about ten categories; 64 leaves room for new ones.
    app_category_seconds: Annotated[dict[AppCategory, Count], Field(max_length=64)]

    @model_validator(mode="after")
    def _ends_after_start(self):
        if self.completed_at < self.started_at:
            raise ValueError("completed_at is before started_at")
        return self
