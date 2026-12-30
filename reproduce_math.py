"""Recompute the held-out MATH results of EdgeTriage from the stored per-request arrays.

    python reproduce_math.py

Everything is refitted here: the prompt head and the cloud-length head on the 5,452 fit problems, and the Stage-2
risk combiners, the kernel reference and the local-length head on the 1,500 development problems. The 1,000
held-out problems are only scored. Needs numpy and scipy, no GPU, and under a minute on a laptop.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from edgetriage import replay
from edgetriage.fit import fit_answer_side, fit_prompt_side

RHOS = (100, 200, 500, 1000)          # the price of a cloud token in local tokens
DRAWS = (0, 1, 2)                     # three independent draws of five local answers per held-out problem

# The values of the paper, as printed there: mean and standard deviation over the three draws.
PAPER = {
    "edge alone, 1 answer": "46.9 +- 0.8",
    "edge alone, 5 answers (majority)": "55.4 +- 1.2",
    "cloud alone": "98.3",
    "EdgeTriage-1": "80.9 +- 0.4", "EdgeTriage-1, local answers": "0.5",
    "EdgeTriage-3": "85.3 +- 0.5", "EdgeTriage-3, local answers": "2.0",
    "EdgeTriage-5": "87.2 +- 0.6", "EdgeTriage-5, local answers": "3.4",
    "EdgeTriage, per call": "83.5 +- 0.8",
    "EdgeTriage, per token": "81.9 +- 0.7",
}


def mean_std(values) -> str:
    return f"{np.mean(values):.1f} +- {np.std(values, ddof=1):.1f}"


def shared_cost_range(req, kept_cost) -> tuple[float, float]:
    """The range of cost of a Table 2 cell: the costs that every compared design reaches.

    Its lower end is the highest of the cheapest costs of the designs. On held-out MATH this is the cheapest point
    of the sequential-stopping baseline: two local answers, a third one when the first two differ, and no cloud
    call. Its upper end is the lowest of their most expensive costs, which is the most expensive kept
    configuration of EdgeTriage itself.
    """
    first_two_agree = (req.answer_id[:, 0] == req.answer_id[:, 1]) & (req.answer_id[:, 0] >= 0)
    decoded = np.where(first_two_agree, req.tokens[:, :2].sum(axis=1), req.tokens[:, :3].sum(axis=1))
    return float(decoded.mean()), float(np.max(kept_cost))


def price_mode_outcomes(side, req, prompt_risk, cloud_length, local_tokens, billing, rho, mean_cloud_tokens):
    """Outcomes of the plug-in policy on stored requests at every multiplier of the grid."""
    cloud_cost = cloud_length if billing == "token" else np.full(len(req), mean_cloud_tokens)
    n = replay.stage1_trace(side.policy, prompt_risk, cloud_cost, local_tokens / rho)
    return replay.replay_price_mode(side.policy, req, n, side.stage2_risk(req, prompt_risk), cloud_cost, billing)


def main() -> dict:
    t0 = time.time()
    fit = np.load(replay.DATA / "math_fit.npz")
    dev, parts = replay.load("dev"), [replay.load("dev", part=0), replay.load("dev", part=1)]
    held = [replay.load("heldout", draw=d) for d in DRAWS]
    got = {}

    # ---- the prompt side, on the fit problems ----
    prompt = fit_prompt_side(fit["hidden"], fit["first_correct"], fit["cloud_tokens"])
    head = prompt.head
    print(f"prompt head: {len(head.w) + 1} weights, fitted on {len(fit['hidden']):,} problems; L2 weight {head.l2:g} "
          f"chosen by 5-fold cross-validation   [{time.time() - t0:.0f}s]")
    s_held, len_held = head.risk(held[0].hidden), prompt.cloud_length.tokens(held[0].hidden)

    # ---- the models alone ----
    got["edge alone, 1 answer"] = mean_std([100 * h.first(1)[1].mean() for h in held])
    got["edge alone, 5 answers (majority)"] = mean_std([100 * h.first(5)[1].mean() for h in held])
    got["cloud alone"] = f"{100 * held[0].cloud_correct.mean():.1f}"

    # ---- share mode (Table 3, MATH): the mean over 19 cloud shares, 0.05 to 0.95 ----
    for k in (1, 3, 5):
        accuracy, answers = zip(*[replay.share_mode_mean(h, s_held, k) for h in held])
        got[f"EdgeTriage-{k}"], got[f"EdgeTriage-{k}, local answers"] = mean_std(accuracy), f"{np.mean(answers):.1f}"

    # ---- price mode (Table 2, held-out MATH): accuracy at an equal cost ----
    # The held-out problems are scored with an answer side fitted on all development problems. The multipliers
    # that are kept are chosen on the development problems, where each of the two parts is scored by the fit of
    # the other part.
    dev_side = fit_answer_side(dev, head.risk(dev.hidden))
    s_part = [head.risk(p.hidden) for p in parts]
    len_part = [prompt.cloud_length.tokens(p.hidden) for p in parts]
    part_side = [fit_answer_side(parts[i], s_part[i]) for i in (0, 1)]
    held_local = dev_side.local_length.tokens(held[0].hidden)
    levels = {}
    print("\nprice mode, accuracy at an equal cost (%) in each of the three draws")
    for billing in ("call", "token"):
        for rho in RHOS:
            outs = [price_mode_outcomes(part_side[1 - i], parts[i], s_part[i], len_part[i],
                                        part_side[1 - i].local_length.tokens(parts[i].hidden), billing, rho,
                                        dev_side.mean_cloud_tokens) for i in (0, 1)]
            kept = replay.pareto(*replay.points({f: np.concatenate([o[f] for o in outs], axis=1) for f in outs[0]}, rho))
            levels[billing, rho] = []
            for d in DRAWS:
                out = price_mode_outcomes(dev_side, held[d], s_held, len_held, held_local, billing, rho,
                                          dev_side.mean_cloud_tokens)
                cost, accuracy = replay.points({f: out[f][kept] for f in out}, rho)
                levels[billing, rho].append(replay.accuracy_over_costs(cost, accuracy, *shared_cost_range(held[d], cost)))
            print(f"  per {billing:5s}, a cloud token costs {rho:4d} local tokens, {len(kept):2d} multipliers kept:   "
                  + "  ".join(f"{x:.2f}" for x in levels[billing, rho]))
        got[f"EdgeTriage, per {billing}"] = mean_std(np.mean([levels[billing, rho] for rho in RHOS], axis=0))

    # ---- the report ----
    print("\nHeld-out MATH, 1,000 problems; mean +- std over the three draws           recomputed     paper")
    rows = (("Accuracy of each model alone (%)", ("edge alone, 1 answer", "edge alone, 5 answers (majority)", "cloud alone")),
            ("Share mode, Table 3: mean accuracy over 19 cloud shares (%), and local answers per request",
             ("EdgeTriage-1", "EdgeTriage-1, local answers", "EdgeTriage-3", "EdgeTriage-3, local answers",
              "EdgeTriage-5", "EdgeTriage-5, local answers")),
            ("Price mode, Table 2: accuracy at an equal cost (%), mean over the four price ratios",
             ("EdgeTriage, per call", "EdgeTriage, per token")))
    for title, names in rows:
        print(title)
        for name in names:
            print(f"    {name:66s}{got[name]:>13s}   {PAPER[name]:>11s}")
    differ = [name for name in PAPER if got[name] != PAPER[name]]
    print(f"\n{len(PAPER) - len(differ)} of {len(PAPER)} values equal the paper's"
          + (f"; different: {differ}" if differ else "") + f"   [{time.time() - t0:.0f}s]")
    return {"levels": levels, "differ": differ}


if __name__ == "__main__":
    sys.exit(1 if main()["differ"] else 0)
