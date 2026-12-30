"""Replay of the two modes on stored answers, and the accounting of accuracy and cost.

A request set holds, for every request, the frozen prompt state h(x), up to five stored local answers (the id of
each final answer, whether it is correct, and its decoded tokens), and whether the cloud answer is correct with its
written tokens. A policy that asks for n local answers of a request reads the first n stored ones.

Cost of a request, in local tokens: its decoded local tokens + rho * its cloud bill, where the cloud bill is the
written tokens of its cloud answer ("token" billing) or the mean length of a cloud answer for every sent request
("call" billing).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import share_mode
from .evidence import vote
from .price_mode import LAMBDA_GRID, PriceModePolicy

DATA = Path(__file__).resolve().parents[1] / "data"
SHARES = tuple(round(0.05 * i, 2) for i in range(1, 20))      # the 19 cloud shares, 0.05 to 0.95


@dataclass
class RequestSet:
    hidden: np.ndarray           # [N, m] float32
    answer_id: np.ndarray        # [N, K] ids of the final answers, -1 for none
    correct: np.ndarray          # [N, K] 1 when the local answer is correct
    tokens: np.ndarray           # [N, K] decoded tokens of the local answer
    cloud_correct: np.ndarray    # [N]
    cloud_tokens: np.ndarray     # [N]
    half: np.ndarray             # [N] the fixed random half of each request (share-mode cutoffs)
    _cache: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.cloud_correct)

    def first(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(agreement, correctness of the selected answer, decoded tokens) of the first n local answers."""
        if n not in self._cache:
            index, agreement = vote(self.answer_id, n)
            right = self.correct[np.arange(len(self)), index].astype(np.float64)
            self._cache[n] = (agreement, right, self.tokens[:, :n].sum(axis=1).astype(np.float64))
        return self._cache[n]


def load(name: str, draw: int | None = None, part: int | None = None) -> RequestSet:
    """name: "heldout" (pick a draw 0-2 of the five local answers) or "dev" (optionally one of its two parts)."""
    z = np.load(DATA / f"math_{name}.npz")
    keep = np.ones(len(z["cloud_correct"]), bool) if part is None else z["part"] == part
    per_draw = lambda a: (a if draw is None else a[draw])[keep]
    return RequestSet(z["hidden"][keep], per_draw(z["answer_id"]), per_draw(z["correct"]), per_draw(z["tokens"]),
                      z["cloud_correct"][keep].astype(np.float64), z["cloud_tokens"][keep].astype(np.float64),
                      z["half"][keep])


# ---------------------------------------------------------------------------------------------------------------
# Share mode
# ---------------------------------------------------------------------------------------------------------------

def replay_share_mode(req: RequestSet, first_score: np.ndarray, k: int, share: float) -> dict:
    """EdgeTriage-k at one cloud share: per-request probability of sending, expected correctness, local answers."""
    agreement, right, _ = req.first(k)
    if k == 1:
        send = share_mode.stage1_only(first_score, share, req.half)
        drew = 1.0 - send
    else:
        send, drew = share_mode.two_stage(first_score, agreement, share, req.half)
    return {"send": send, "correct": send * req.cloud_correct + (1.0 - send) * right, "answers": k * drew}


def share_mode_mean(req: RequestSet, first_score: np.ndarray, k: int, shares=SHARES) -> tuple[float, float]:
    """(accuracy in %, local answers per request), each a mean over the cloud shares."""
    pts = [replay_share_mode(req, first_score, k, b) for b in shares]
    return (100.0 * float(np.mean([p["correct"].mean() for p in pts])),
            float(np.mean([p["answers"].mean() for p in pts])))


# ---------------------------------------------------------------------------------------------------------------
# Price mode
# ---------------------------------------------------------------------------------------------------------------

def stage1_trace(policy: PriceModePolicy, prompt_risk, cloud_cost, local_cost, lam_grid=LAMBDA_GRID) -> np.ndarray:
    """[L, N]: the batch size n(x) of every request at every multiplier. It depends on the prompt only."""
    surplus = policy.prefill(prompt_risk)
    return np.stack([policy.stage1(surplus, cloud_cost, local_cost, lam) for lam in lam_grid])


def replay_price_mode(policy: PriceModePolicy, req: RequestSet, n_trace: np.ndarray, stage2_risk: dict,
                      cloud_cost: np.ndarray, billing: str, lam_grid=LAMBDA_GRID) -> dict:
    """Outcomes of the plug-in policy at every multiplier: {"correct", "local", "cloud"}, each [L, N].

    stage2_risk: {n: [N]} the Stage-2 risk of each request after its first n stored answers.
    local: decoded local tokens. cloud: the cloud bill of the request (0 when it is kept).
    """
    bill = req.cloud_tokens if billing == "token" else np.full(len(req), req.cloud_tokens.mean())  # realized call bill uses split mean; decisions use dev cloud_cost
    out = {f: np.zeros(n_trace.shape) for f in ("correct", "local", "cloud")}
    for i, lam in enumerate(lam_grid):
        n = n_trace[i]
        sent = n == 0
        right = np.zeros(len(req))
        for k in policy.batch_sizes:
            if k == 0:
                continue
            _, right_k, tokens_k = req.first(k)
            drew = n == k
            out["local"][i, drew] = tokens_k[drew]
            right[drew] = right_k[drew]
            if k >= 2:                                   # one answer is kept unchecked
                sent |= drew & policy.stage2(stage2_risk[k], cloud_cost, lam)
        out["correct"][i] = np.where(sent, req.cloud_correct, right)
        out["cloud"][i] = sent * bill
    return out


# ---------------------------------------------------------------------------------------------------------------
# Frontier of accuracy against cost
# ---------------------------------------------------------------------------------------------------------------

def points(outcomes: dict, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """(mean cost of a request in local tokens, accuracy in %) of every configuration."""
    return outcomes["local"].mean(axis=1) + rho * outcomes["cloud"].mean(axis=1), 100.0 * outcomes["correct"].mean(axis=1)


def pareto(cost: np.ndarray, accuracy: np.ndarray) -> list[int]:
    """The configurations that no other one beats in both cost and accuracy, in rising order of the cost. Of
    configurations with the same cost and accuracy, the first is kept."""
    kept = []
    for i in range(len(cost)):
        if ((cost <= cost[i]) & (accuracy >= accuracy[i]) & ((cost < cost[i]) | (accuracy > accuracy[i]))).any():
            continue
        if ((cost[:i] == cost[i]) & (accuracy[:i] == accuracy[i])).any():
            continue
        kept.append(i)
    return sorted(kept, key=lambda i: (cost[i], accuracy[i]))


def accuracy_over_costs(cost: np.ndarray, accuracy: np.ndarray, low: float, high: float, n: int = 99) -> float:
    """The mean accuracy of a frontier over n costs at equal distances inside (low, high), read by straight lines
    between neighbouring configurations."""
    order = np.argsort(cost, kind="stable")
    at = np.linspace(low, high, n + 2)[1:-1]
    return float(np.mean(np.interp(at, cost[order], accuracy[order])))
