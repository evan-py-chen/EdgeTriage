"""Price mode: the plug-in two-stage policy of Eq. (3) with the kernel surrogate of Eq. (7) (Sections 3.1-3.3).

For a multiplier lam and a price ratio rho, a request x has the plug-in keep threshold

    tau(x) = lam * c_c(x) + 1 - p_c,

where c_c(x) is its predicted cloud cost and p_c the cloud accuracy prior. Keeping a local answer of risk r is worth
(tau(x) - r)_+ more than sending the request.

    Stage 1 (before decoding):  n(x) = argmax_n { W_n(x, lam) - lam * n * c_e(x) },  n = 0 sends the request,
    Stage 2 (after n answers):  send iff r_n(x, Z_n) > tau(x),

with c_e(x) the predicted cost of one local answer (its predicted tokens divided by rho) and W_n the expected
surplus of drawing n answers, smoothed over graded reference requests by a Gaussian kernel on the logit of s(x):

    W_n(x, lam) = sum_j kappa(x, x_j) * (tau(x) - r_n(x_j, Z_n,j))_+ .
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .heads import logit

BANDWIDTH = 0.40                                                              # nu, in standard deviations of the reference logits
LAMBDA_GRID = np.concatenate([[0.0], np.geomspace(1e-6, 0.08, 99), [1.0]])    # the multipliers that trace a frontier


@dataclass
class Reference:
    """The graded reference requests of the kernel surrogate.

    prompt_risk: [M] s(x_j).  first_wrong: [M] 1 when the first local answer of x_j is wrong.
    stage2_risk: {n: [M]} the Stage-2 risk r_n(x_j, Z_n,j) for every checked batch size n >= 2.
    cloud_prior: the mean accuracy of the cloud model on the reference requests (p_c).
    """
    prompt_risk: np.ndarray
    first_wrong: np.ndarray
    stage2_risk: dict
    cloud_prior: float


class Surplus:
    """W_n(., lam) of Eq. (7) for a fixed batch of requests, as a function of their thresholds tau.

    The reference risks are sorted once. The sum over the reference requests with a risk under tau(x) is then a
    prefix sum, so every multiplier costs one lookup for a request.
    """

    def __init__(self, kernel: np.ndarray, risk: np.ndarray):
        order = np.argsort(risk, kind="stable")
        self.risk = np.asarray(risk, np.float64)[order]
        k = kernel[:, order]
        zero = np.zeros((len(k), 1))
        self.weight = np.hstack([zero, np.cumsum(k, axis=1)])                        # sum of kappa over r_j < tau
        self.weighted_risk = np.hstack([zero, np.cumsum(k * self.risk, axis=1)])     # sum of kappa * r_j over r_j < tau

    def __call__(self, tau: np.ndarray) -> np.ndarray:
        under = np.searchsorted(self.risk, tau, side="left")
        rows = np.arange(len(tau))
        return tau * self.weight[rows, under] - self.weighted_risk[rows, under]


class PriceModePolicy:
    def __init__(self, reference: Reference, batch_sizes=(0, 1, 2, 3, 4, 5), bandwidth: float = BANDWIDTH):
        self.ref = reference
        self.batch_sizes = tuple(batch_sizes)
        self.z_ref = logit(reference.prompt_risk)
        self.nu = bandwidth * float(np.std(self.z_ref))

    def kernel(self, prompt_risk: np.ndarray) -> np.ndarray:
        """[N, M] normalized Gaussian weights between the requests and the reference requests."""
        d = (logit(prompt_risk)[:, None] - self.z_ref[None, :]) / self.nu
        k = np.exp(-0.5 * d * d)
        return k / k.sum(axis=1, keepdims=True)

    def threshold(self, cloud_cost: np.ndarray, lam: float) -> np.ndarray:
        """tau(x) = lam * c_c(x) + 1 - p_c."""
        return lam * np.asarray(cloud_cost, np.float64) + (1.0 - self.ref.cloud_prior)

    def prefill(self, prompt_risk: np.ndarray) -> dict:
        """What Stage 1 needs for a batch of requests, from their prompt risks s(x) alone: {n: tau -> W_n}.

        One answer is kept with no check, so W_1 = tau - (the kernel-smoothed risk of a first answer).
        """
        kernel = self.kernel(np.atleast_1d(prompt_risk))
        first_risk = kernel @ np.asarray(self.ref.first_wrong, np.float64)
        surplus = {1: lambda tau: tau - first_risk}
        surplus.update({n: Surplus(kernel, self.ref.stage2_risk[n]) for n in self.batch_sizes if n >= 2})
        return surplus

    def stage1(self, surplus: dict, cloud_cost: np.ndarray, local_cost: np.ndarray, lam: float) -> np.ndarray:
        """n(x) for every request: the batch size with the largest surplus net of its local cost (0: send now).

        surplus: the result of `prefill`.  cloud_cost: [N] predicted cost of a cloud call, c_c(x).
        local_cost: [N] predicted cost of one local answer in the same unit (predicted local tokens / rho).
        """
        tau = self.threshold(cloud_cost, lam)
        best_value, best_n = np.zeros(len(tau)), np.zeros(len(tau), int)
        for n in self.batch_sizes:
            if n == 0:
                continue
            value = surplus[n](tau) - lam * n * np.asarray(local_cost, np.float64)
            better = value > best_value
            best_value, best_n = np.where(better, value, best_value), np.where(better, n, best_n)
        return best_n

    def stage2(self, stage2_risk: np.ndarray, cloud_cost: np.ndarray, lam: float) -> np.ndarray:
        """True where the request is sent after its local answers: r_n(x, Z_n) > tau(x)."""
        return np.asarray(stage2_risk) > self.threshold(cloud_cost, lam)
