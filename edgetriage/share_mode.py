"""Share mode, EdgeTriage-k: a fixed cloud share b and at most k local answers (Section 3.3).

Stage 1 ranks the requests by the first score (the prompt head's risk s(x), or s(x) divided by the predicted cloud
length when the cloud is paid by the token). Requests above the band are sent before any decoding. All other
requests draw k local answers. Stage 2 sends the requests of the band with the lowest agreement, until the share b
is reached. The band is the quantile window (1 - b - below, 1 - b + above] of the first score.

All cutoffs are quantiles of unlabeled scores. To keep them apart from the requests they decide, they are set on one
half of a request set and applied to the other half.
"""
from __future__ import annotations

import numpy as np

TIE = 1e-3          # the weight of the first score inside the band: r~_k(x) = 1 - a(x) + TIE * first score
BAND = (0.2, 0.2)   # (below, above): the widths of the band as shares of the requests


def cutoff(score: np.ndarray, share: float) -> tuple[float, float]:
    """(t, f): send the requests with a score above t and the fraction f of those equal to t, so that the sent
    share is `share`."""
    s = np.asarray(score, np.float64)
    for t in sorted(set(s.tolist()), reverse=True):
        above, equal = float((s > t).mean()), float((s == t).mean())
        if above + equal >= share - 1e-12:
            return t, min(1.0, max(0.0, (share - above) / equal))
    return -np.inf, 1.0


def send(score: np.ndarray, t: float, f: float) -> np.ndarray:
    """The probability of sending each request under the cutoff (t, f): 1 above t, f at t, 0 below."""
    s = np.asarray(score, np.float64)
    return np.where(s > t, 1.0, np.where(s == t, f, 0.0))


def _halves(half: np.ndarray):
    a, b = np.nonzero(half == 0)[0], np.nonzero(half == 1)[0]
    return ((a, b), (b, a))


def stage1_only(first_score: np.ndarray, share: float, half: np.ndarray) -> np.ndarray:
    """EdgeTriage-1: the prompt head decides alone. Returns the probability of sending each request."""
    s = np.asarray(first_score, np.float64)
    if share <= 0.0:
        return np.zeros(len(s))
    if share >= 1.0:
        return np.ones(len(s))
    g = np.empty(len(s))
    for fit, held in _halves(half):
        g[held] = send(s[held], *cutoff(s[fit], share))
    return g


def band_score(first_score: np.ndarray, agreement: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The order in which requests are sent: above the band first, then the band by low agreement (the first score
    breaks ties), then the requests under the band."""
    s = np.asarray(first_score, np.float64)
    inside = (1.0 - np.asarray(agreement, np.float64)) + TIE * s
    return np.where(s > hi, 3.0 + s, np.where(s < lo, -2.0 + TIE * s, inside))


def two_stage(first_score: np.ndarray, agreement: np.ndarray, share: float, half: np.ndarray,
              band=BAND) -> tuple[np.ndarray, np.ndarray]:
    """EdgeTriage-k for k >= 2.

    first_score: [N]. agreement: [N] a(x) of the k local answers (read only where a request draws them).
    Returns (send, drew): the probability of sending each request, and whether it drew its k local answers.
    """
    s, a = np.asarray(first_score, np.float64), np.asarray(agreement, np.float64)
    below, above = band
    if share >= 1.0:
        return np.ones(len(s)), np.zeros(len(s), bool)
    if share <= 0.0:
        return np.zeros(len(s)), np.ones(len(s), bool)
    g, drew = np.empty(len(s)), np.empty(len(s), bool)
    for fit, held in _halves(half):
        lo = float(np.quantile(s[fit], max(0.0, 1.0 - share - below)))
        hi = float(np.quantile(s[fit], min(1.0, 1.0 - share + above)))
        g[held] = send(band_score(s[held], a[held], lo, hi), *cutoff(band_score(s[fit], a[fit], lo, hi), share))
        drew[held] = s[held] <= hi          # only the requests above the band are sent before decoding
    return g, drew
