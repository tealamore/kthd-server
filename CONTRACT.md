# KTHD Backend API Contract

This document specifies the HTTP endpoints, request/response JSON schemas, HTTP verbs, headers, status codes and the shared bandit math for the KTHD Android application and its backend.

The app decides whether to notify the participant with a **resilient bandit**: the backend makes the decision when it can be reached, and when it can't, the phone makes the same kind of decision itself from local copies of the participant's bandit and the global bandit. The phone learns from rewards while offline and sends what it learned when it is back online. Both sides use the same Thompson sampling policy, defined in *Bandit Model* below. The two implementations must follow it exactly.

---

## Global Request Headers

All HTTP requests sent by the mobile app automatically include the following HTTP headers via OkHttp interceptor:

| Header Name | Type | Example | Description |
| :--- | :--- | :--- | :--- |
| `Content-Type` | `string` | `application/json` | Standard JSON payload format |
| `X-Device-ID` | `string` | `8f3a21b4c5e67890` | Participant's unique 64-bit Android ID |
| `Idempotency-Key` | `string` | `3f1c9a7e-2b4d-4e8a-9c6f-0d5b7a1e2f34` | UUID generated once per request and reused on every retry of that request. See *Delivery & Retry Semantics*. |
| `X-API-Key` | `string` | `k3J9...` | Shared secret built into the app. When the backend has a key configured (`JITAI_API_KEY`), every endpoint except `/health` requires it, and a missing or wrong key gets `401 Unauthorized`. |

---

## Endpoints Summary

| Endpoint Path | HTTP Verb | Purpose | Delivery | Request Model | Response Model |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `/decision` | `POST` | Ask the backend whether to notify for a context | Direct | `DecisionPayload` | `DecisionResponse` |
| `/reward` | `POST` | Report the reward for a context the backend decided | Direct | `RewardPayload` | `RewardResponse` |
| `/bandit/sync` | `POST` | Upload any observations the phone handled offline and download the current bandits | Direct | `BanditSyncPayload` | `Bandits` |
| `/consent` | `POST` | Record participant informed consent agreement | Queued | `ConsentPayload` | `ConsentResponse` |
| `/participant/delete` | `POST` | Request deletion of all backend data for a participant ID | Queued | `DeleteParticipantPayload` | `DeleteParticipantResponse` |
| `/error` | `POST` | Report a non-2xx response the app received, so developers can be alerted | Queued | `ErrorReportPayload` | `ErrorReportResponse` |
| `/task` | `POST` | Record a task the participant completed | Queued | `TaskPayload` | `TaskResponse` |

`POST /context` is no longer used. `POST /decision` replaces it.

---

## Delivery & Retry Semantics

### Direct requests (`/decision`, `/reward`, `/bandit/sync`)

Direct requests are sent immediately, outside the queue, and a failed request is **never resent**. If one fails, the phone falls back to its local bandits:

| Request | Phone timeout | On failure (network error, timeout or any non-2xx) |
| :--- | :--- | :--- |
| `POST /decision` | 3 s for the whole call | The phone makes the decision locally (see *Local decisions*). |
| `POST /reward` | 10 s | The phone applies the reward to its local bandits and uploads it later through `/bandit/sync`. |
| `POST /bandit/sync` | 10 s | The phone keeps the bandits and pending observations it already has; they go in the next sync. |

A response that arrives after the phone's timeout is ignored. The backend must therefore expect that a decision it returned may never have been seen by the phone. In that case the phone's own decision for the same `context_id` arrives later through `/bandit/sync` and takes precedence (see `/bandit/sync`).

After every successful `/decision` or `/reward`, the phone sends `/bandit/sync`.

Direct requests are not ordered behind queued ones, so a `/decision` or `/bandit/sync` can reach the backend before a queued `/consent` from the same device. The phone only makes decisions after the participant has consented locally.

### Queued requests (`/consent`, `/participant/delete`, `/error`, `/task`)

The app persists every queued request in a local queue before sending it, so requests survive being offline and the app being closed.

* **Order**: requests are sent strictly in the order they were created. A request is never sent before an older one (e.g. a new `/consent` is never sent before a pending `/participant/delete`).
* **Retried**: network failures, timeouts, `5xx`, `408` and `429`. Retried with exponential backoff, in the background, until accepted. While the oldest request is being retried, newer requests wait behind it.
* **Not retried**: any other non-`2xx` response (e.g. `400`). The request is dropped and reported to `/error`.
  A `401` (missing or wrong `X-API-Key`) is dropped too. Its report to `/error` is also rejected with `401`, so a bad key only shows up in the server's logs.
* **Deletion first**: a participant data deletion wipes every request still queued on the device, so `/participant/delete` is sent immediately and is never held up by older requests that are failing.
* **Duplicates**: the app never sends a request again once it has received a `2xx` for it. A request whose response was lost (e.g. a timeout after the server processed it) is retried with the **same** `Idempotency-Key` and the **same** body. The backend should store processed keys and, when a key is seen again, return the original response (`2xx`) without processing the request a second time. Different requests never share a key.

### Identifiers

* `context_id` is a UUID string generated by the phone when a context is created. It identifies that context, its decision and its reward on every endpoint, and is never reused, including after a data deletion.
* The backend must treat `context_id` as the unit of de-duplication for learning: **each context's reward is applied to the bandits at most once**, whichever endpoint (`/reward` or `/bandit/sync`) delivers it and however many times it is delivered.

---

## Bandit Model

### Context features

A context `s` is built from two fields:

| Field | Type | Encoding into `s` |
| :--- | :--- | :--- |
| `app_type` | `string` | One-hot over `policy.features.app_types`, in that order. A value not in the list encodes as all zeros (the reference category). |
| `focused_task` | `boolean` | `1` if the task is a focused task, else `0` |

`app_type` is the foreground app's Android category, sent as a stable name rather than the localized title: one of `GAME`, `AUDIO`, `VIDEO`, `IMAGE`, `SOCIAL`, `NEWS`, `MAPS`, `PRODUCTIVITY`, `ACCESSIBILITY`, `UNDEFINED` (`ApplicationInfo.CATEGORY_*`). Apps with no category, or whose category can't be read, are `UNDEFINED`.

So `s = [onehot(app_type)..., focused_task]`, of length `d = len(app_types) + 1`.

`continuous_duration` and `switch_count` are still sent and logged, but are not model features.

### Reward model

The arm `A` is `1` (notify) or `0` (don't notify). The expected reward is linear:

$$\mathbb E[R\mid s,A] = b_0 + b_1^\top s + A\,c_0 + A\,c_1^\top s = x(s,A)^\top\theta$$

with feature vector and coefficients, of length `p = 2d + 2`, **always in this order**:

```
x(s, A) = [ 1, s_1 … s_d, A, A·s_1 … A·s_d ]
θ       = [ b0, b1_1 … b1_d, c0, c1_1 … c1_d ]
```

### Posterior

Each bandit (global, and participant-specific) is a Bayesian linear regression with known noise variance `σ² = policy.noise_variance`. Its posterior over `θ` is Gaussian, sent in **natural parameters**:

* `precision` — `Λ = Σ⁻¹`, a symmetric positive-definite `p × p` matrix, sent as an array of `p` rows.
* `eta` — `η = Λμ`, an array of length `p`.

The mean and covariance are `μ = Λ⁻¹η` and `Σ = Λ⁻¹`.

### Reward value

The scalar reward `R` used to update a bandit is computed from a reward observation as:

```
R = reward.screen_locked * (screen_locked ? 1 : 0)
  + reward.app_closed    * (app_closed    ? 1 : 0)
  + reward.time_to_close * (1 − time_to_close / 300)
```

with the weights from `policy.reward`. The weights are non-negative and sum to 1, so `R` is always in `[0, 1]`. The `time_to_close` term is `1` if the app was closed immediately and `0` if it was never closed (`time_to_close = 300`).

The reward is computed by whichever side applies it: the backend for rewards it receives on `/reward`, and the phone for rewards of pending observations.

### Update

Applying a reward `R` observed for context `s` and arm `A`, with `x = x(s, A)`:

```
Λ ← Λ + x xᵀ / σ²
η ← η + x R  / σ²
```

Every reward updates **both** the global bandit and the participant's bandit. If the participant has no bandit yet, only the global one is updated (the backend creates the participant's bandit from its prior when it receives the observation).

### Decision (Thompson sampling)

The combined estimate is

$$\hat{\mathbb E}[R\mid s,A] = \alpha\,\mathbb E[R\mid s,A]_{global} + (1-\alpha)\,\mathbb E[R\mid s,A]_{i}$$

with `α = policy.alpha` (`0.5`). Only the difference between the arms matters, which is `aᵀθ` with

```
a = x(s, 1) − x(s, 0) = [ 0, 0 … 0, 1, s_1 … s_d ]
```

Thompson sampling draws `θ_global` and `θ_i` from their posteriors and notifies when the combined difference is positive. For two arms this has a closed form, which both sides must use so that the probability is exact and identical:

```
m = α · aᵀμ_global + (1 − α) · aᵀμ_i
v = α² · aᵀΣ_global a + (1 − α)² · aᵀΣ_i a
π = Φ(m / √v)                       Φ = standard normal CDF
                                    (if v = 0: π = 1 if m > 0, 0 if m < 0, 0.5 if m = 0)
π = clamp(π, policy.min_probability, policy.max_probability)
notify = uniform(0, 1) < π
```

* **No participant bandit**: use the global bandit alone, i.e. `α = 1`.
* **No bandits at all** (the phone has never downloaded any): `π = 0.5`, not clamped.

`π` is the probability of notifying and is reported with every decision as `probability`.

### Worked example

Policy: `app_types = ["SOCIAL", "GAME"]`, `alpha = 0.5`, `min_probability = 0.1`, `max_probability = 0.9`, `noise_variance = 1`, reward weights `1/3` each.
Context: `app_type = "SOCIAL"`, `focused_task = true`.

**Decision**

```
s = [1, 0, 1]                              d = 3, p = 8
a = [0, 0, 0, 0, 1, 1, 0, 1]

global:      precision = 2·I,  eta = [0.2, 0, 0, 0, 0.4, 0.2, -0.2, 0.4]
participant: precision = 4·I,  eta = [0, 0, 0, 0, -1.6, 0, 0, 0.4]

aᵀμ_global = 0.5       aᵀΣ_global a = 1.5
aᵀμ_i      = -0.3      aᵀΣ_i a      = 0.75
m = 0.1   v = 0.5625   m/√v = 0.13333   π = 0.5530
```

With no participant bandit, the same context gives `m/√v = 0.5/√1.5 = 0.40825`, `π = 0.6585`.

**Update**, after notifying (`A = 1`) and observing `screen_locked = true`, `app_closed = true`, `time_to_close = 45`:

```
R = (1 + 1 + (1 − 45/300)) / 3 = 0.95
x = x(s, 1) = [1, 1, 0, 1, 1, 1, 0, 1]
Λ ← Λ + x xᵀ        (adds 1 to every entry Λ[j][k] where x_j = x_k = 1)
η ← η + 0.95 · x    (global: [1.15, 0.95, 0, 0.95, 1.35, 1.15, -0.2, 1.35])
```

### Phone-side bookkeeping (informative)

The phone keeps the last bandits it downloaded plus a list of **pending observations**: contexts whose decision was made locally, or whose reward could not be delivered to `/reward`. Its local bandits are always the downloaded bandits with the rewards of the pending observations applied on top. When new bandits are downloaded, the phone replaces its copies and re-applies the rewards of the observations still pending. Observations leave the pending list once a `/bandit/sync` containing them is accepted (the phone keeps them for 7 days as a local log). A sync made while a context's reward window is still running doesn't include that context; it goes in a later sync.

If `policy.policy_version` changes (for example a new `app_types` list, which changes `p`), the phone drops its old copies. Pending observations keep their raw fields, so they are re-encoded under the new policy.

**The reward window survives the app being killed or the phone restarting.** The phone saves the window's progress as it goes. When the app runs again, it fills in the time it wasn't watching from Android's usage history (another app coming to the foreground, the screen turning off, the keyguard, a shutdown or restart) and finishes the window. Such rewards are flagged with `window_recovered: true`. Because of this, a reward can reach the backend well after its 5 minutes are up, e.g. only when the participant next opens the app after a restart.

---

## Study Log

Every context is an intervention opportunity for analysis, and the backend is the system of record for all of them: it receives each one through `/decision`, `/reward` or `/bandit/sync`. For each `context_id` the backend must keep, and never overwrite except as described in *Backend processing* of `/bandit/sync`:

| Group | Fields | Source |
| :--- | :--- | :--- |
| Identity | `device_id`, `context_id`, `task_id` | every request |
| Context | `timestamp`, `app_type`, `continuous_duration`, `focused_task`, `switch_count` | `/decision` or sync observation |
| Decision | `source` (`backend` / `local`), `notify`, `probability`, `policy_version`, `global_version`, `participant_version`, whether a backend decision was delivered to the phone | `/decision` response the backend gave, or sync `decision` |
| Delivery | `notification_shown` | `/reward` or sync `decision` |
| Reward | `screen_locked`, `app_closed`, `time_to_close`, `window_started_at`, `window_recovered`, and the computed `R` | `/reward` or sync `reward` |
| Bookkeeping | when each part was received and through which endpoint; when the reward was applied to the bandits and the bandit versions it produced | backend |

Notes for analysis:

* **`probability`** is the probability the decision was drawn with (after clamping), whoever drew it. Use it for inverse-probability weighting; it is exact for both backend and local decisions.
* **`notify` vs `notification_shown`**: `notify` is the decision; `notification_shown` says whether Android actually displayed it (it is `false` if the participant blocked notifications). `null` means the phone didn't get to record it (rare: the app was killed straight after deciding).
* **`window_recovered: true`** means part of the reward window was reconstructed from usage history rather than watched live. Such rewards are slightly coarser (see *Phone-side bookkeeping*); consider a sensitivity analysis with and without them.
* **`reward: null`** means no reward is available for the context. The current app always reconstructs one, so this should not normally occur.
* A participant data deletion removes that participant's rows from the log.

### Tasks

Alongside the log of contexts, the backend keeps one row per completed task, from `/task`: `device_id`, `task_id`, `task_name` (as the participant typed it), `focused_task`, `started_at`, `completed_at`, `duration_sec` and `app_category_seconds`. A task's contexts in the log share its `task_id`. A task the participant never completes (for example, the app is uninstalled while it is active) has no row. A participant data deletion removes their tasks too.

---

## Endpoint Specifications

### 1. Request a Decision

Sent when a participant reaches the continuous app usage threshold (5 minutes of one app other than KTHD, with interruptions of up to 10 s allowed; an interruption is timed from leaving the app to coming back, however many other apps it passes through) during an active task. If the participant stays in that same run, it is sent again 5 minutes after the previous decision's 5-minute reward window closes, so at about 5, 15, 25 minutes and so on of one app; reward windows never overlap, and `continuous_duration` gives the run's length so far. A run that ends (a break longer than 10 s) starts the count again from zero. Sent directly with a 3 s timeout and never retried. The backend logs the context, makes the decision with the policy above, and returns it.

* **HTTP Verb**: `POST`
* **Path**: `/decision`

#### Request Body (`application/json`)
```json
{
  "context_id": "6b1f0c2e-8d4a-4b7e-9f3c-2a5d8e1b7c90",
  "task_id": 101,
  "device_id": "8f3a21b4c5e67890",
  "app_type": "SOCIAL",
  "continuous_duration": 64,
  "focused_task": true,
  "switch_count": 3,
  "timestamp": 1700000000000
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `context_id` | `string` (UUID) | Yes | Identifier of this context, generated by the phone |
| `task_id` | `number` (Long) | Yes | Identifier of the active task (local to the device) |
| `device_id` | `string` | Yes | Unique Participant Android ID |
| `app_type` | `string` | Yes | Category of the foreground app (see *Context features*) |
| `continuous_duration` | `number` (Long) | Yes | Continuous usage duration in seconds |
| `focused_task` | `boolean` | Yes | Whether the active task is a focused task |
| `switch_count` | `number` (Int) | Yes | Total count of app switches during the active task. Logged only; not a model feature |
| `timestamp` | `number` (Long) | Yes | Epoch milliseconds when the context was recorded |

#### Response Body (`200 OK`)
```json
{
  "notify": true,
  "probability": 0.5636,
  "global_version": 42,
  "participant_version": 7,
  "policy_version": 1
}
```

#### Response Schema
| Field | Type | Description |
| :--- | :--- | :--- |
| `notify` | `boolean` | If `true`, the app shows the notification. |
| `probability` | `number` | `π`, the probability of notifying that the decision was drawn with. |
| `global_version` | `integer` | Version of the global bandit used. |
| `participant_version` | `integer` \| `null` | Version of the participant bandit used, or `null` if the participant has none (`α = 1`). |
| `policy_version` | `integer` | Policy the decision was made under. |

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` | Success | Decision made. |
| `400 Bad Request` | Client Error | Malformed JSON or invalid data types. The phone decides locally and reports to `/error`. |
| `500 Internal Server Error` | Server Error | The phone decides locally and reports to `/error`. |

#### Local decisions

When `/decision` fails, the phone decides with its local bandits using the same policy, shows the notification if `notify` is `true`, and records the context and decision as a pending observation with `source: "local"`.

The reward for a local decision is **never sent to `/reward`**. When its reward window ends, the phone computes `R`, applies it to its local bandits, and immediately tries `/bandit/sync` with the observation in it. If that sync fails, the observation stays pending and goes in a later sync.

---

### 2. Report Reward Information

Sent when the 5-minute (300 second) reward window of a decision **made by the backend** ends, whether or not it notified. If the app was killed or the phone restarted during the window, this is when the phone next runs and finishes the window (see *Phone-side bookkeeping*), so it can be late. Never sent for a local decision (see *Local decisions*). Sent directly with a 10 s timeout and never retried. The backend computes `R` (see *Reward value*) and updates the global and participant bandits, unless a reward for this `context_id` has already been applied.

If the request fails, the phone applies the reward to its local bandits and uploads it through `/bandit/sync`. Because a request can time out after the backend processed it, the same reward may arrive both here and through `/bandit/sync`; it must be applied only once.

* **HTTP Verb**: `POST`
* **Path**: `/reward`

#### Request Body (`application/json`)
```json
{
  "device_id": "8f3a21b4c5e67890",
  "context_id": "6b1f0c2e-8d4a-4b7e-9f3c-2a5d8e1b7c90",
  "task_id": 101,
  "screen_locked": true,
  "app_closed": true,
  "time_to_close": 45,
  "notification_shown": true,
  "window_started_at": 1700000001200,
  "window_recovered": false
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `device_id` | `string` | Yes | Unique Participant Android ID |
| `context_id` | `string` (UUID) | Yes | Context this reward belongs to |
| `task_id` | `number` (Long) | Yes | Associated task ID |
| `screen_locked` | `boolean` | Yes | `true` if the screen was locked or turned off at any point during the 5-minute window |
| `app_closed` | `boolean` | Yes | `true` if the target app was closed/backgrounded at any point during the 5-minute window |
| `time_to_close` | `number` (Int) | Yes | Seconds (0 to 300) it took to close the target app; 300 if not closed |
| `notification_shown` | `boolean` \| `null` | Yes | Whether a notification was actually displayed (see *Study Log*) |
| `window_started_at` | `number` (Long) | Yes | Epoch milliseconds when the reward window started (just after the decision) |
| `window_recovered` | `boolean` | Yes | `true` if part of the window was reconstructed from Android's usage history rather than watched live |

#### Response Body (`200 OK`)
```json
{
  "success": true
}
```

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` | Success | Reward recorded (or already recorded for this `context_id`). |
| `400 Bad Request` | Client Error | Missing or invalid fields. The phone handles the reward locally and reports to `/error`. |
| `404 Not Found` | Client Error | Unknown `context_id`. The phone handles the reward locally and reports to `/error`. |
| `500 Internal Server Error` | Server Error | The phone handles the reward locally and reports to `/error`. |

---

### 3. Sync Bandits

The single bandit call. It uploads the observations the phone handled offline (if any) and its local copies of the bandits (if any), and returns everything the phone needs to make decisions locally. With no pending observations it is simply a download.

Sent directly, never through the queue:

* after every successful `/decision` or `/reward`;
* whenever the phone applies a reward locally (the reward window of a local decision ended, or a `/reward` failed);
* when the app starts (after any interrupted reward windows have been finished);
* by a background job whenever the network is available and the phone has pending observations, with exponential backoff until one is accepted.

If it fails, the phone keeps its current bandits and its pending observations, which go in the next sync. Every attempt is a new request built from the phone's state at that moment, with its own `Idempotency-Key`, so an observation can arrive in more than one request (see *Backend processing*).

**At most 2,000 observations per request.** A phone with more pending sends the 2,000 oldest, and as soon as that request is accepted, the next 2,000, until none are left. The backend answers `400` to a request with more. The cap keeps every sync under the backend's 1 MiB request limit: a typical 2,000 are about 940 KB of JSON, and even with the largest realistic field values they stay under 1 MiB. A phone can't reach the cap in normal use: the 2-week study produces at most about 4,000 observations per phone in total, and they are normally sent within minutes.

* **HTTP Verb**: `POST`
* **Path**: `/bandit/sync`

#### Request Body (`application/json`)
```json
{
  "device_id": "8f3a21b4c5e67890",
  "observations": [
    {
      "context_id": "6b1f0c2e-8d4a-4b7e-9f3c-2a5d8e1b7c90",
      "task_id": 101,
      "app_type": "SOCIAL",
      "continuous_duration": 64,
      "focused_task": true,
      "switch_count": 3,
      "timestamp": 1700000000000,
      "decision": {
        "source": "local",
        "notify": true,
        "probability": 0.5636,
        "global_version": 42,
        "participant_version": 7,
        "policy_version": 1,
        "notification_shown": true
      },
      "reward": {
        "screen_locked": true,
        "app_closed": true,
        "time_to_close": 45,
        "window_started_at": 1700000001200,
        "window_recovered": false
      }
    }
  ],
  "local_bandits": {
    "policy_version": 1,
    "global": {
      "base_version": 42,
      "precision": [["... p rows of p numbers ..."]],
      "eta": ["... p numbers ..."]
    },
    "participant": {
      "base_version": 7,
      "precision": [["... p rows of p numbers ..."]],
      "eta": ["... p numbers ..."]
    }
  }
}
```

A plain download, from a phone with no pending observations:

```json
{
  "device_id": "8f3a21b4c5e67890",
  "observations": [],
  "local_bandits": null
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `device_id` | `string` | Yes | Unique Participant Android ID |
| `observations` | `Observation[]` | Yes | Every pending observation whose 5-minute reward window is over, oldest first, at most 2,000 (the oldest 2,000 if there are more). Empty if there are none. |
| `local_bandits` | `object` \| `null` | Yes | The phone's local bandits, for verification only (see below): the downloaded bandits with the rewards in this request's `observations` applied, and no others. `null` if `observations` is empty or the phone has no bandits. |
| `local_bandits.policy_version` | `integer` | Yes | Policy the local bandits were built under. |
| `local_bandits.global` / `.participant` | `object` \| `null` | Yes | Local copy, with `base_version` = the `version` it was downloaded as, and `precision`/`eta` after the phone's local updates. `participant` is `null` if the phone has no participant bandit. |

`Observation`:

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `context_id`, `task_id`, `app_type`, `continuous_duration`, `focused_task`, `switch_count`, `timestamp` | | Yes | As in `/decision`. |
| `decision.source` | `string` | Yes | `"local"` if the phone made the decision, `"backend"` if it came from `/decision`. |
| `decision.notify` | `boolean` | Yes | Whether the participant was notified. |
| `decision.probability` | `number` | Yes | `π` the decision was drawn with (`0.5` if the phone had no bandits). |
| `decision.global_version` | `integer` \| `null` | Yes | Global bandit version used (the downloaded `version` the local copy was based on), `null` if none. |
| `decision.participant_version` | `integer` \| `null` | Yes | Participant bandit version used, `null` if none. |
| `decision.policy_version` | `integer` \| `null` | Yes | Policy the decision was made under, `null` if the phone had no bandits. |
| `decision.notification_shown` | `boolean` \| `null` | Yes | Whether a notification was actually displayed (see *Study Log*). |
| `reward` | `object` \| `null` | Yes | `screen_locked`, `app_closed`, `time_to_close`, `window_started_at` and `window_recovered` as in `/reward`, or `null` if no reward is available. |

#### Backend processing

For each observation, in order:

1. If the backend has no record of `context_id`, store the context and decision.
2. If it has a record from `/decision` but the observation's `decision.source` is `"local"`, the phone never received the backend's decision: replace the stored decision with the observation's, and mark the backend's as not delivered.
3. If `reward` is not `null` and no reward has been applied for `context_id`, store it and apply it to the global bandit and the participant's bandit (creating the participant's bandit from the prior if needed), as in *Update*.
4. Otherwise skip it: it is a duplicate.

Then return the current bandits.

The backend learns from `observations`, **not** from `local_bandits`. The local copies can't be merged safely on their own: they would count a reward twice if a `/reward` timed out after the backend processed it, and they can't tell the backend which rewards they contain. They let the backend check the phone's arithmetic: each copy should equal that bandit at `base_version` with the rewards in `observations` applied (under the request's `policy_version`). A mismatch should be logged for developers but must not fail the request.

#### Response Body (`200 OK`) — `Bandits`

The current bandits, including every observation in the request.

```json
{
  "policy": {
    "policy_version": 1,
    "alpha": 0.5,
    "min_probability": 0.1,
    "max_probability": 0.9,
    "noise_variance": 1.0,
    "features": {
      "app_types": ["SOCIAL", "GAME"]
    },
    "reward": {
      "screen_locked": 0.3333,
      "app_closed": 0.3333,
      "time_to_close": 0.3334
    }
  },
  "global": {
    "version": 42,
    "precision": [[2, 0, 0, 0, 0, 0, 0, 0], "... p rows of p numbers ..."],
    "eta": [0.2, 0, 0, 0, 0.4, 0.2, -0.2, 0.4]
  },
  "participant": {
    "version": 7,
    "precision": [[4, 0, 0, 0, 0, 0, 0, 0], "... p rows of p numbers ..."],
    "eta": [0, 0, 0, 0, -1.6, 0, 0, 0.4]
  }
}
```

#### Response Schema
| Field | Type | Description |
| :--- | :--- | :--- |
| `policy.policy_version` | `integer` | Changes whenever any other `policy` field changes. |
| `policy.alpha` | `number` | Weight `α` of the global bandit, in `[0, 1]`. |
| `policy.min_probability` | `number` | Lower clamp for `π`, in `[0, 0.5]`. The study uses `0.1`. |
| `policy.max_probability` | `number` | Upper clamp for `π`, in `[0.5, 1]`. The study uses `0.9`. |
| `policy.noise_variance` | `number` | `σ²`, greater than 0. |
| `policy.features.app_types` | `string[]` | Categories that get a one-hot column, in column order. |
| `policy.reward.screen_locked` / `.app_closed` / `.time_to_close` | `number` | Weights of the reward value `R`: non-negative, summing to 1. |
| `global` | `Bandit` | The global bandit. Always present. |
| `participant` | `Bandit` \| `null` | This participant's bandit, or `null` if they don't have one yet. |

`Bandit`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `version` | `integer` | Increases every time the backend updates this bandit. |
| `precision` | `number[][]` | `Λ`, `p` rows of `p` numbers, symmetric positive-definite. |
| `eta` | `number[]` | `η = Λμ`, `p` numbers. |

`p` must equal `2 · (len(policy.features.app_types) + 1) + 2`. The phone treats a response where it doesn't as a failed sync.

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` | Success | Observations processed; bandits returned. The phone removes the observations it sent from its pending list. |
| `400 Bad Request` | Client Error | Malformed request. The phone keeps its observations and reports to `/error`. |
| `500 Internal Server Error` | Server Error | The phone keeps its observations, reports to `/error`, and tries again later. |

---

### 4. Record Informed Consent

Triggered when the participant accepts the Informed Consent agreement upon first opening the app, or during background retries if offline.

* **HTTP Verb**: `POST`
* **Path**: `/consent`

#### Request Body (`application/json`)
```json
{
  "device_id": "8f3a21b4c5e67890",
  "consented": true,
  "consent_time_utc": "2026-10-21T12:00:00Z"
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `device_id` | `string` | Yes | Unique Participant Android ID |
| `consented` | `boolean` | Yes | Consent status (`true`) |
| `consent_time_utc` | `string` | Yes | Timestamp formatted in ISO 8601 UTC format |

#### Response Body (`200 OK`)
```json
{
  "success": true
}
```

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` / `201 Created` | Success | Consent record registered successfully. |
| `400 Bad Request` | Client Error | Missing required fields or invalid timestamp. |
| `500 Internal Server Error` | Server Error | Backend database or server error while persisting consent. |

---

### 5. Delete Participant Data

Triggered when the participant confirms data deletion from the Settings screen. At the same time the app withdraws consent, stops data collection, cancels any requests still queued, and erases study data on the device, **including its local copies of the bandits and its pending observations**. No further data is sent for this device until a new `/consent` (which is always sent after the deletion request).

The backend deletes the participant's bandit and tasks along with the rest of their data. Rewards already applied to the global bandit stay in it.

* **HTTP Verb**: `POST`
* **Path**: `/participant/delete`

#### Request Body (`application/json`)
```json
{
  "device_id": "8f3a21b4c5e67890"
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `device_id` | `string` | Yes | Unique Participant Android ID to delete |

#### Response Body (`200 OK`)
```json
{
  "success": true
}
```

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` | Success | Participant data deletion request processed. |
| `400 Bad Request` | Client Error | Missing or invalid `device_id`. |
| `500 Internal Server Error` | Server Error | Backend failure during data deletion. |

---

### 6. Report Error

Sent automatically when another request receives a non-`2xx` response:

* every non-retryable response (e.g. `4xx`) to a queued request: the original request is dropped;
* the first retryable response (`5xx`, `408`, `429`) for a given queued request; later retries of the same request are not reported again;
* every non-`2xx` response to a direct request (`/decision`, `/reward`, `/bandit/sync`). A failed direct request is never resent, so `will_retry` is always `false` for them.

Network failures and timeouts have no response and are not reported. Failures of `/error` itself are never reported. Error reports are queued and retried like any other queued request.

* **HTTP Verb**: `POST`
* **Path**: `/error`

#### Request Body (`application/json`)
```json
{
  "device_id": "8f3a21b4c5e67890",
  "request_type": "REWARD",
  "endpoint": "POST /reward",
  "idempotency_key": "3f1c9a7e-2b4d-4e8a-9c6f-0d5b7a1e2f34",
  "http_status": 400,
  "error_type": "HttpException",
  "error_message": "HTTP 400 Bad Request",
  "response_body": "{\"error\": \"context_id not found\"}",
  "request_body": "{\"device_id\":\"8f3a21b4c5e67890\",\"context_id\":\"6b1f0c2e-...\",...}",
  "attempts": 1,
  "will_retry": false,
  "occurred_at_utc": "2026-11-18T15:00:00Z"
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `device_id` | `string` | Yes | Unique Participant Android ID |
| `request_type` | `string` | Yes | One of `DECISION`, `REWARD`, `BANDIT_SYNC`, `CONSENT`, `DELETE_PARTICIPANT`, `TASK` |
| `endpoint` | `string` | Yes | HTTP verb and path of the failed request, e.g. `POST /reward` |
| `idempotency_key` | `string` | Yes | `Idempotency-Key` of the failed request (the error report itself is sent with its own key) |
| `http_status` | `integer` | No | HTTP status code received (`null` if the failure was not an HTTP response, e.g. an unparseable body) |
| `error_type` | `string` | Yes | Client-side exception class name |
| `error_message` | `string` | No | Client-side exception message |
| `response_body` | `string` | No | Response body received, truncated to 2000 characters |
| `request_body` | `string` | Yes | JSON body of the failed request |
| `attempts` | `integer` | Yes | Number of times the request has been attempted, including this one (always `1` for direct requests) |
| `will_retry` | `boolean` | Yes | Whether the app will retry the original request |
| `occurred_at_utc` | `string` | Yes | ISO-8601 UTC timestamp of the failure |

#### Response Body (`200 OK`)
```json
{
  "success": true
}
```

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` | Success | Error report recorded. |
| `400 Bad Request` | Client Error | Malformed error report (dropped by the app, not retried). |
| `500 Internal Server Error` | Server Error | Backend failure; the app retries. |

---

### 7. Record a Completed Task

Sent when the participant completes a task. Queued and retried like `/consent` (see *Delivery & Retry Semantics*), so a task completed offline is sent once the phone is back online. The backend stores one row per task (see *Study Log*, *Tasks*). The same task sent again under a new `Idempotency-Key` (same `device_id`, `task_id` and `started_at`) is accepted and not stored twice. `task_id` restarts from 1 if the app is reinstalled, which is why `started_at` is part of a task's identity.

* **HTTP Verb**: `POST`
* **Path**: `/task`

#### Request Body (`application/json`)
```json
{
  "device_id": "8f3a21b4c5e67890",
  "task_id": 101,
  "task_name": "Write chapter 2",
  "focused_task": true,
  "started_at": 1700000000000,
  "completed_at": 1700001800500,
  "app_category_seconds": {
    "PRODUCTIVITY": 1260,
    "SOCIAL": 300,
    "UNDEFINED": 45
  }
}
```

#### Request Schema
| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `device_id` | `string` | Yes | Unique Participant Android ID |
| `task_id` | `number` (Long) | Yes | Identifier of the task on the device; the same `task_id` its contexts carry |
| `task_name` | `string` | Yes | The task's name as the participant typed it, at most 500 characters (the app cuts longer names) |
| `focused_task` | `boolean` | Yes | Whether the participant marked the task as a focused task |
| `started_at` | `number` (Long) | Yes | Epoch milliseconds when the task was started |
| `completed_at` | `number` (Long) | Yes | Epoch milliseconds when the task was completed. Not before `started_at` |
| `app_category_seconds` | `object` | Yes | Seconds each app category was in the foreground during the task, from Android's usage history between `started_at` and `completed_at`. Keys are the category names used for `app_type` (see *Context features*); values are whole seconds. KTHD itself and the home screen are left out, and so are categories with no time. At most 64 keys. May be empty |

The backend stores `duration_sec = (completed_at − started_at) / 1000`, rounded down.

#### Response Body (`200 OK`)
```json
{
  "success": true
}
```

#### HTTP Status Codes
| Code | Reason | Description |
| :--- | :--- | :--- |
| `200 OK` | Success | Task recorded, or already recorded. |
| `400 Bad Request` | Client Error | Missing fields, wrong types, `completed_at` before `started_at`, a name over 500 characters, or more than 64 categories. Dropped by the app and reported to `/error`. |
| `500 Internal Server Error` | Server Error | Backend failure; the app retries. |
