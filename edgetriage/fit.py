"""The offline fit of EdgeTriage (Section 3.2). The edge model stays frozen: every part is a convex fit on stored
hidden states and on graded local answers.

    prompt side   on the fit problems:   the prompt head s(x) and the cloud-length head
    answer side   on graded requests that have stored local answers:   the Stage-2 risk combiners, the kernel
                  reference of the surplus W_n, the cloud accuracy prior, and the local-length head
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import heads
from .price_mode import PriceModePolicy, Reference

CHECKED = (2, 3, 4, 5)        # the batch sizes with a Stage-2 check
CLOUD_LENGTH_L2 = 1000.0
LOCAL_LENGTH_L2 = 100.0


@dataclass
class PromptSide:
    head: heads.PromptHead
    cloud_length: heads.LengthHead


def fit_prompt_side(hidden: np.ndarray, first_correct: np.ndarray, cloud_tokens: np.ndarray) -> PromptSide:
    return PromptSide(heads.fit_prompt_head(hidden, 1 - np.asarray(first_correct)),
                      heads.fit_length_head(hidden, cloud_tokens, CLOUD_LENGTH_L2))


@dataclass
class AnswerSide:
    combiners: dict                    # {n: RiskCombiner}
    policy: PriceModePolicy
    local_length: heads.LengthHead     # predicted tokens of one local answer
    mean_cloud_tokens: float           # the price of a cloud call under "call" billing

    def stage2_risk(self, req, prompt_risk: np.ndarray) -> dict:
        """{n: r_n(x, Z_n)} of stored requests, from their first n local answers."""
        return {n: self.combiners[n].risk(features(req, prompt_risk, n)) for n in CHECKED}


def features(req, prompt_risk: np.ndarray, n: int) -> np.ndarray:
    agreement, _, tokens = req.first(n)
    return heads.stage2_features(prompt_risk, agreement, tokens, n)


def fit_answer_side(req, prompt_risk: np.ndarray) -> AnswerSide:
    """req: a replay.RequestSet with five graded local answers for every request. prompt_risk: s(x) on it."""
    combiners = {n: heads.fit_risk_combiner(features(req, prompt_risk, n), req.first(n)[1]) for n in CHECKED}
    reference = Reference(prompt_risk=prompt_risk, first_wrong=1.0 - req.first(1)[1],
                          stage2_risk={n: combiners[n].risk(features(req, prompt_risk, n)) for n in CHECKED},
                          cloud_prior=float(req.cloud_correct.mean()))
    local_length = heads.fit_length_head(req.hidden, req.first(5)[2] / 5.0, LOCAL_LENGTH_L2)
    return AnswerSide(combiners, PriceModePolicy(reference), local_length, float(req.cloud_tokens.mean()))
