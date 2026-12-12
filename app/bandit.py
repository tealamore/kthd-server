"""Bandit math from CONTRACT.md (Bandit Model). Must match BanditMath.kt on the phone exactly.

Pure functions, no database. Matrices are lists of rows; vectors are lists.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    version: int
    alpha: float
    min_probability: float
    max_probability: float
    noise_variance: float
    app_types: tuple[str, ...]
    reward_weights: dict           # screen_locked, app_closed, time_to_close
    prior_precision: float

    @property
    def d(self) -> int:
        return len(self.app_types) + 1

    @property
    def p(self) -> int:
        return 2 * self.d + 2

    def validate(self) -> None:
        """The same checks the phone makes on a policy (CONTRACT.md, /bandit/sync response)."""
        w = self.reward_weights
        problems = [
            msg for ok, msg in [
                (0 <= self.alpha <= 1, "alpha must be in [0, 1]"),
                (0 <= self.min_probability <= 0.5, "min_probability must be in [0, 0.5]"),
                (0.5 <= self.max_probability <= 1, "max_probability must be in [0.5, 1]"),
                (self.noise_variance > 0, "noise_variance must be > 0"),
                (self.prior_precision > 0, "prior_precision must be > 0"),
                (set(w) == {"screen_locked", "app_closed", "time_to_close"},
                 "reward weights must be screen_locked, app_closed, time_to_close"),
                (all(v >= 0 for v in w.values()), "reward weights must be non-negative"),
                (math.isclose(sum(w.values()), 1.0, abs_tol=1e-9), "reward weights must sum to 1"),
                (len(set(self.app_types)) == len(self.app_types), "app_types must be unique"),
            ] if not ok
        ]
        if problems:
            raise ValueError("Invalid policy: " + "; ".join(problems))

    def config(self) -> dict:
        """Everything that defines this policy version, for the policies table."""
        return {
            "alpha": self.alpha,
            "min_probability": self.min_probability,
            "max_probability": self.max_probability,
            "noise_variance": self.noise_variance,
            "features": {"app_types": list(self.app_types)},
            "reward": dict(self.reward_weights),
            "prior_precision": self.prior_precision,
        }

    def wire(self) -> dict:
        """The `policy` object of a /bandit/sync response (the phone never gets the prior)."""
        return {
            "policy_version": self.version,
            "alpha": self.alpha,
            "min_probability": self.min_probability,
            "max_probability": self.max_probability,
            "noise_variance": self.noise_variance,
            "features": {"app_types": list(self.app_types)},
            "reward": dict(self.reward_weights),
        }


@dataclass
class Bandit:
    version: int
    precision: list[list[float]]   # Lambda, p x p
    eta: list[float]               # Lambda * mu, length p


def prior(policy: Policy) -> Bandit:
    p = policy.p
    precision = [[policy.prior_precision if j == k else 0.0 for k in range(p)] for j in range(p)]
    return Bandit(version=0, precision=precision, eta=[0.0] * p)


def encode(policy: Policy, app_type: str, focused_task: bool) -> list[float]:
    """s = [onehot(app_type) over policy.app_types (unknown -> all zeros)..., focused_task]."""
    return [1.0 if app_type == t else 0.0 for t in policy.app_types] + [1.0 if focused_task else 0.0]


def features(s: list[float], arm: int) -> list[float]:
    """x(s, A) = [1, s..., A, A*s...]."""
    return [1.0, *s, float(arm), *(arm * v for v in s)]


def advantage(s: list[float]) -> list[float]:
    """a = x(s, 1) - x(s, 0) = [0, 0...0, 1, s...]."""
    return [0.0] * (len(s) + 1) + [1.0, *s]


def reward_value(policy: Policy, screen_locked: bool, app_closed: bool, time_to_close: int) -> float:
    w = policy.reward_weights
    ttc = min(max(time_to_close, 0), 300)
    return (w["screen_locked"] * (1.0 if screen_locked else 0.0)
            + w["app_closed"] * (1.0 if app_closed else 0.0)
            + w["time_to_close"] * (1 - ttc / 300))


def update(policy: Policy, bandit: Bandit, s: list[float], arm: int, reward: float) -> None:
    """In place: precision += x x^T / sigma^2, eta += x R / sigma^2, version += 1."""
    x = features(s, arm)
    nv = policy.noise_variance
    for j, xj in enumerate(x):
        if xj:
            row = bandit.precision[j]
            for k, xk in enumerate(x):
                if xk:
                    row[k] += xj * xk / nv
            bandit.eta[j] += xj * reward / nv
    bandit.version += 1


def _cholesky(a: list[list[float]]) -> list[list[float]]:
    """Lower-triangular L with L L^T = a. Raises ValueError if a isn't positive-definite."""
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = a[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if total <= 0:
                    raise ValueError("precision matrix is not positive-definite")
                L[i][i] = math.sqrt(total)
            else:
                L[i][j] = total / L[j][j]
    return L


def _forward_solve(L: list[list[float]], b: list[float]) -> list[float]:
    """y with L y = b."""
    y = []
    for i, row in enumerate(L):
        y.append((b[i] - sum(row[k] * y[k] for k in range(i))) / row[i])
    return y


def _mean_and_variance(bandit: Bandit, a: list[float]) -> tuple[float, float]:
    """(a^T mu, a^T Sigma a) via a Cholesky factor of Lambda; never inverts it.

    With Lambda = L L^T and z = L^-1 a:  a^T Sigma a = z.z  and  a^T mu = z.(L^-1 eta).
    """
    L = _cholesky(bandit.precision)
    z = _forward_solve(L, a)
    w = _forward_solve(L, bandit.eta)
    return sum(zi * wi for zi, wi in zip(z, w)), sum(zi * zi for zi in z)


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def probability(policy: Policy, s: list[float], global_: Bandit, participant: Bandit | None) -> float:
    """pi, the clamped Thompson-sampling probability of notifying."""
    a = advantage(s)
    mg, vg = _mean_and_variance(global_, a)
    if participant is None:
        m, v = mg, vg
    else:
        mi, vi = _mean_and_variance(participant, a)
        alpha = policy.alpha
        m = alpha * mg + (1 - alpha) * mi
        v = alpha ** 2 * vg + (1 - alpha) ** 2 * vi
    if v == 0:
        pi = 1.0 if m > 0 else 0.0 if m < 0 else 0.5
    else:
        pi = _normal_cdf(m / math.sqrt(v))
    return min(max(pi, policy.min_probability), policy.max_probability)
