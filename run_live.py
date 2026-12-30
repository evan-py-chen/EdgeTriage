"""Algorithm 1 in price mode on a live, frozen edge model, one request at a time.

    python run_live.py                       # the five problems of examples/problems.json
    python run_live.py --billing token --rho 200 --lam 1e-3   # the cloud paid by the token, cheaper local tokens
    python run_live.py --problem "How many primes are below 50?"

Needs torch and transformers, and downloads Qwen2.5-1.5B-Instruct (3 GB) on the first run. One GPU is enough. On a
CPU a request takes minutes; --max-new-tokens 1024 shortens the wait (the paper uses 8,192). The heads are fitted
first, from the stored arrays of data/. The cloud model is not called here: a request that the policy sends is
reported as sent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from edgetriage import heads, replay
from edgetriage.edge_model import EdgeModel
from edgetriage.evidence import final_answer, group_ids, majority
from edgetriage.fit import fit_answer_side, fit_prompt_side


def triage(problem, edge, prompt, side, rho, lam, billing, max_new_tokens):
    """One request through Stage 1 and Stage 2. Returns a record of what happened."""
    policy = side.policy
    pre = edge.prefill(problem)                                     # Stage 1: one pass over the prompt
    hidden = pre.hidden[None]
    risk = prompt.head.risk(hidden)                                 # s(x)
    cloud_cost = prompt.cloud_length.tokens(hidden) if billing == "token" else np.array([side.mean_cloud_tokens])
    local_tokens = side.local_length.tokens(hidden)
    n = int(policy.stage1(policy.prefill(risk), cloud_cost, local_tokens / rho, lam)[0])
    rec = {"prompt_risk": float(risk[0]), "predicted_cloud_tokens": float(prompt.cloud_length.tokens(hidden)[0]),
           "predicted_local_tokens": float(local_tokens[0]), "n": n, "answers": [], "decoded_tokens": 0}
    if n == 0:
        return {**rec, "decision": "send", "why": "Stage 1: sent before decoding"}
    answers = edge.answers(pre, n, max_new_tokens=max_new_tokens)   # Stage 2: n answers from the cached prompt
    finals = [final_answer(a["text"]) for a in answers]
    rec.update(answers=finals, decoded_tokens=sum(a["tokens"] for a in answers))
    if n == 1:                                                      # one answer is kept with no check
        return {**rec, "decision": "keep", "why": "Stage 1: one local answer, kept with no check",
                "returned": finals[0] if finals[0] is not None else answers[0]["text"]}
    index, agreement = majority(group_ids(finals))
    stage2_risk = side.combiners[n].risk(heads.stage2_features(risk, [agreement], [rec["decoded_tokens"]], n))
    send = bool(policy.stage2(stage2_risk, cloud_cost, lam)[0])
    why = (f"Stage 2: agreement {agreement:.2f}, risk {stage2_risk[0]:.2f} "
           f"{'>' if send else '<='} threshold {policy.threshold(cloud_cost, lam)[0]:.2f}")
    chosen = finals[index] if finals[index] is not None else answers[index]["text"]
    return {**rec, "decision": "send" if send else "keep", "why": why, "returned": None if send else chosen}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problems", default=str(Path(__file__).parent / "examples" / "problems.json"))
    p.add_argument("--problem", help="one problem as text, in place of the file")
    p.add_argument("--rho", type=float, default=100.0, help="the price of a cloud token in local tokens")
    p.add_argument("--lam", type=float, default=2e-3, help="the multiplier: larger values keep more requests local")
    p.add_argument("--billing", choices=("token", "call"), default="call",
                   help="the cloud paid with one price for a call, or by the token of its answer")
    p.add_argument("--max-new-tokens", type=int, default=8192, help="the length limit of a local answer")
    args = p.parse_args()

    print("fitting the heads on the stored arrays ...", flush=True)
    fit = np.load(replay.DATA / "math_fit.npz")
    dev = replay.load("dev")
    prompt = fit_prompt_side(fit["hidden"], fit["first_correct"], fit["cloud_tokens"])
    side = fit_answer_side(dev, prompt.head.risk(dev.hidden))
    print("loading the edge model ...", flush=True)
    edge = EdgeModel()
    rows = [{"problem": args.problem}] if args.problem else json.load(open(args.problems, encoding="utf-8"))
    for row in rows:
        rec = triage(row["problem"], edge, prompt, side, args.rho, args.lam, args.billing, args.max_new_tokens)
        print(f"\n{row['problem']}")
        print(f"  s(x) = {rec['prompt_risk']:.2f}, predicted cloud tokens {rec['predicted_cloud_tokens']:.0f}, "
              f"predicted tokens of a local answer {rec['predicted_local_tokens']:.0f}  ->  n(x) = {rec['n']}")
        if rec["answers"]:
            what = "final answer of the local answer" if rec["n"] == 1 else \
                f"final answers of the {rec['n']} local answers"
            print(f"  {what}: {rec['answers']}  ({rec['decoded_tokens']} decoded tokens)")
        print(f"  {rec['decision'].upper()}  ({rec['why']})"
              + (f"  returned: {rec['returned']}" if rec["decision"] == "keep" else "")
              + (f"  [reference: {row['answer']}]" if "answer" in row else ""), flush=True)


if __name__ == "__main__":
    main()
