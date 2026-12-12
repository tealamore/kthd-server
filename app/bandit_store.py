"""Loading and saving policies and bandits in SQLite."""
import json
import sqlite3

from . import policy as policy_settings
from . import bandit
from .bandit import Bandit, Policy, prior
from .db import now_utc

GLOBAL = ""  # device_id of the global bandit's row


def configured_policy() -> Policy:
    """The policy defined in app/policy.py."""
    return Policy(
        version=policy_settings.POLICY_VERSION,
        alpha=policy_settings.ALPHA,
        min_probability=policy_settings.MIN_PROBABILITY,
        max_probability=policy_settings.MAX_PROBABILITY,
        noise_variance=policy_settings.NOISE_VARIANCE,
        app_types=tuple(policy_settings.APP_TYPES),
        reward_weights=dict(policy_settings.REWARD_WEIGHTS),
        prior_precision=policy_settings.PRIOR_PRECISION,
    )


def setup(conn: sqlite3.Connection, policy: Policy) -> None:
    """Record the policy and make sure the global bandit exists. Run at startup."""
    policy.validate()
    config = json.dumps(policy.config(), sort_keys=True)
    row = conn.execute("SELECT config FROM policies WHERE policy_version = ?",
                       (policy.version,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO policies (policy_version, config, created_at) VALUES (?, ?, ?)",
                     (policy.version, config, now_utc()))
    elif json.loads(row[0]) != json.loads(config):
        raise RuntimeError(
            f"app/policy.py differs from the stored policy_version {policy.version}. "
            "Bump POLICY_VERSION when changing the policy."
        )

    versions = {r[0] for r in conn.execute("SELECT DISTINCT policy_version FROM bandits")}
    if versions - {policy.version}:
        # Bandits built under another policy must be rebuilt from the observations
        # (CONTRACT.md, /bandit/sync). That arrives with /bandit/sync.
        raise RuntimeError(
            f"Bandits exist for policy_version {sorted(versions)}, not {policy.version}. "
            "Rebuilding bandits after a policy change isn't implemented yet."
        )
    if get_bandit(conn, policy, GLOBAL) is None:
        save_bandit(conn, policy, GLOBAL, prior(policy))
    conn.commit()


def get_bandit(conn: sqlite3.Connection, policy: Policy, device_id: str) -> Bandit | None:
    """The global bandit (device_id = GLOBAL) or a participant's, or None if there isn't one."""
    row = conn.execute(
        "SELECT version, precision, eta FROM bandits WHERE device_id = ? AND policy_version = ?",
        (device_id, policy.version),
    ).fetchone()
    if row is None:
        return None
    return Bandit(version=row[0], precision=json.loads(row[1]), eta=json.loads(row[2]))


def save_bandit(conn: sqlite3.Connection, policy: Policy, device_id: str, bandit: Bandit) -> None:
    """Insert or replace a bandit. Doesn't commit."""
    conn.execute(
        """INSERT INTO bandits (device_id, policy_version, version, precision, eta, updated_at)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT (device_id) DO UPDATE SET policy_version = excluded.policy_version,
               version = excluded.version, precision = excluded.precision,
               eta = excluded.eta, updated_at = excluded.updated_at""",
        (device_id, policy.version, bandit.version, json.dumps(bandit.precision),
         json.dumps(bandit.eta), now_utc()),
    )


def apply_reward(conn: sqlite3.Connection, policy: Policy, row, reward, endpoint: str) -> None:
    """Apply a context's reward to the global and participant bandits, once.

    Shared by /reward and /bandit/sync. The caller must hold the write lock
    (db.write_transaction) and have checked that row["reward_applied_at"] is
    NULL; the observation and both bandits then commit together, so a retry
    can never apply the same reward twice.

    `row` is the observation; `reward` has screen_locked, app_closed,
    time_to_close, window_started_at and window_recovered. Uses the current
    policy for the encoding and the reward weights, and the arm actually played.
    """
    s = bandit.encode(policy, row["app_type"], bool(row["focused_task"]))
    arm = 1 if row["notify"] else 0
    r = bandit.reward_value(policy, reward.screen_locked, reward.app_closed, reward.time_to_close)

    global_ = get_bandit(conn, policy, GLOBAL)
    participant = get_bandit(conn, policy, row["device_id"]) or prior(policy)
    bandit.update(policy, global_, s, arm, r)
    bandit.update(policy, participant, s, arm, r)
    save_bandit(conn, policy, GLOBAL, global_)
    save_bandit(conn, policy, row["device_id"], participant)

    now = now_utc()
    conn.execute(
        """UPDATE observations SET
               screen_locked = ?, app_closed = ?, time_to_close = ?, window_started_at = ?,
               window_recovered = ?, reward_value = ?, reward_received_at = ?, reward_endpoint = ?,
               reward_applied_at = ?, global_version_after = ?, participant_version_after = ?
           WHERE context_id = ?""",
        (int(reward.screen_locked), int(reward.app_closed), reward.time_to_close,
         reward.window_started_at, int(reward.window_recovered), r, now, endpoint, now,
         global_.version, participant.version, row["context_id"]),
    )
