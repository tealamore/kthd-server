"""The bandit policy: the settings both the backend and the phone use (CONTRACT.md, Bandit Model).

Change a value here and bump POLICY_VERSION in the same commit. The app refuses
to start if the stored policy for this version doesn't match, so a change can't
slip through without a new version.
"""
POLICY_VERSION = 1

ALPHA = 0.5                 # weight of the global bandit; 1 - ALPHA goes to the participant's
MIN_PROBABILITY = 0.1       # clamp for the probability of notifying
MAX_PROBABILITY = 0.9
NOISE_VARIANCE = 0.25       # sigma^2, for rewards in [0, 1]

# Categories that get their own one-hot column, in column order. Anything else,
# including UNDEFINED, encodes as all zeros (the reference category).
APP_TYPES = ["GAME", "AUDIO", "VIDEO", "IMAGE", "SOCIAL", "NEWS", "MAPS", "PRODUCTIVITY",
             "ACCESSIBILITY"]

# Weights of the reward value R. Non-negative, summing to 1.
REWARD_WEIGHTS = {"screen_locked": 1 / 3, "app_closed": 1 / 3, "time_to_close": 1 / 3}

# Prior for every new bandit: precision = PRIOR_PRECISION * I, eta = 0, so it starts at pi = 0.5.
# Backend only; not sent to the phone.
PRIOR_PRECISION = 1.0
