"""Linear heads on frozen hidden states of the edge model (Section 3.2 of the paper).

Every head reads h(x), the last-layer hidden state at the last prompt token, which the prompt prefill of the edge
model already computes. No weight of the edge model is trained: each head is a convex fit on stored states.

    PromptHead      s(x) = sigmoid(w^T h(x) + c), the risk that the first local answer is wrong      (Eq. 5)
    LengthHead      exp(w^T h(x) + c), the tokens that the cloud model (or one local answer) will write
    RiskCombiner    r_n(x, Z_n), the Stage-2 risk of the selected local answer after n answers
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)   # candidate weights of the L2 penalty of the prompt head


# ---------------------------------------------------------------------------------------------------------------
# Prompt head
# ---------------------------------------------------------------------------------------------------------------

def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float, max_iter: int = 300) -> tuple[np.ndarray, float]:
    """Minimize mean log loss + 0.5 * l2 * |w|^2 (no penalty on the bias) with L-BFGS."""
    n, m = x.shape

    def objective(theta):
        w, c = theta[:m], theta[m]
        z = x @ w + c
        loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * (w @ w)
        err = (expit(z) - y) / n
        return loss, np.concatenate([x.T @ err + l2 * w, [err.sum()]])

    res = minimize(objective, np.zeros(m + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-9})
    return res.x[:m], float(res.x[m])


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


@dataclass
class PromptHead:
    """Eq. (5). The scaling of the hidden state is kept apart from w, so the head has m + 1 fitted weights."""
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    c: float
    l2: float
    cv_log_loss: dict

    def risk(self, hidden: np.ndarray) -> np.ndarray:
        """s(x): the probability that the first local answer to x is wrong."""
        return expit(((np.asarray(hidden, np.float64) - self.mean) / self.std) @ self.w + self.c)


def _scaling(hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return hidden.mean(axis=0), np.maximum(hidden.std(axis=0, ddof=1), 1e-8)


def fit_prompt_head(hidden: np.ndarray, first_wrong: np.ndarray, l2_grid=L2_GRID, folds: int = 5,
                    seed: int = 0) -> PromptHead:
    """Fit the prompt head on the fit requests.

    hidden: [N, m] states of the fit prompts. first_wrong: [N], 1 when the first local answer is wrong.
    The weight of the L2 penalty is the one with the lowest held-out log loss in a `folds`-fold cross-validation on
    the fit requests (the scaling is fitted inside each fold, and each of these fits runs at most 300 iterations).
    The head is then fitted on all fit requests.
    """
    hidden, y = np.asarray(hidden, np.float64), np.asarray(first_wrong, np.float64)
    fold = np.empty(len(y), int)
    fold[np.random.default_rng(seed).permutation(len(y))] = np.arange(len(y)) % folds
    cv = {}
    for l2 in l2_grid:
        losses = []
        for k in range(folds):
            fit, out = fold != k, fold == k
            mean, std = _scaling(hidden[fit])
            w, c = fit_logistic((hidden[fit] - mean) / std, y[fit], l2)
            losses.append(log_loss(expit(((hidden[out] - mean) / std) @ w + c), y[out]))
        cv[float(l2)] = float(np.mean(losses))
    best = min(cv, key=lambda l2: (cv[l2], -l2))          # equal losses: the stronger penalty
    mean, std = _scaling(hidden)
    w, c = fit_logistic((hidden - mean) / std, y, best, max_iter=5000)
    return PromptHead(mean, std, w, c, best, cv)


# ---------------------------------------------------------------------------------------------------------------
# Length heads
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class LengthHead:
    """A ridge regression on the standardized hidden state that predicts the logarithm of a token count."""
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    c: float

    def tokens(self, hidden: np.ndarray) -> np.ndarray:
        return np.exp(((np.asarray(hidden, np.float64) - self.mean) / self.std) @ self.w + self.c)


def fit_length_head(hidden: np.ndarray, tokens: np.ndarray, l2: float) -> LengthHead:
    """hidden: [N, m]. tokens: [N] written tokens (of the cloud answer, or the mean of the local answers)."""
    hidden = np.asarray(hidden, np.float64)
    mean, std = hidden.mean(axis=0), np.maximum(hidden.std(axis=0), 1e-6)
    x = (hidden - mean) / std
    y = np.log(np.maximum(np.asarray(tokens, np.float64), 1.0))
    c = float(y.mean())
    w = np.linalg.solve(x.T @ x + l2 * np.eye(x.shape[1]), x.T @ (y - c))
    return LengthHead(mean, std, w, c)


# ---------------------------------------------------------------------------------------------------------------
# Stage-2 risk combiner (answers with a symbolic check)
# ---------------------------------------------------------------------------------------------------------------

def logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def stage2_features(prompt_risk: np.ndarray, agreement: np.ndarray, tokens: np.ndarray, n: int) -> np.ndarray:
    """The four features of the combiner: the logit of 1 - s(x), the agreement a(x) of the n answers, an indicator
    that all n answers agree, and the logarithm of one plus their mean tokens."""
    agreement = np.asarray(agreement, np.float64)
    return np.column_stack([logit(1.0 - np.asarray(prompt_risk, np.float64)), agreement,
                            (agreement == 1.0).astype(np.float64), np.log1p(np.asarray(tokens, np.float64) / n)])


@dataclass
class RiskCombiner:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray          # the bias first

    def risk(self, features: np.ndarray) -> np.ndarray:
        """r_n(x, Z_n): the probability that the majority answer of the n local answers is wrong."""
        x = (np.asarray(features, np.float64) - self.mean) / self.std
        z = np.clip(np.column_stack([np.ones(len(x)), x]) @ self.w, -30.0, 30.0)
        return 1.0 - expit(z)


def fit_risk_combiner(features: np.ndarray, majority_right: np.ndarray, l2: float = 1e-2,
                      max_iter: int = 40) -> RiskCombiner:
    """A logistic regression with an L2 penalty on standardized features, fitted by Newton steps."""
    features, y = np.asarray(features, np.float64), np.asarray(majority_right, np.float64)
    mean, std = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    x = np.column_stack([np.ones(len(y)), (features - mean) / std])
    n, d = x.shape
    reg = np.diag([0.0] + [l2] * (d - 1))
    w = np.zeros(d)
    for _ in range(max_iter):
        p = expit(np.clip(x @ w, -30.0, 30.0))
        grad = x.T @ (p - y) / n + reg @ w
        hess = (x.T * np.maximum(p * (1.0 - p), 1e-8)) @ x / n + reg + 1e-8 * np.eye(d)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return RiskCombiner(mean, std, w)
