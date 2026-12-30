"""Recompute stored prompt states h(x) from the public weights of the edge model and the public problems.

    python verify_states.py            # the first 20 problems of MATH-500
    python verify_states.py --n 100

The 500 problems of MATH-500 are part 0 of the development set in data/math_dev.npz. For each one, this script
builds the prompt, runs the prefill of Qwen2.5-1.5B-Instruct, and compares the hidden state and the prompt head's
risk s(x) with the stored ones. Needs torch, transformers and huggingface_hub; it downloads the model (3 GB) and
the problems of MATH-500 on the first run.

The stored states were computed on a GPU with 16-bit (bfloat16) arithmetic. The same arithmetic is used here on a
GPU. On a CPU the arithmetic is 32-bit, and the states agree up to this difference (a cosine above 0.999).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from huggingface_hub import hf_hub_download

from edgetriage import replay
from edgetriage.edge_model import EdgeModel
from edgetriage.fit import fit_prompt_side

MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=20, help="the number of problems to check")
    args = p.parse_args()

    path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset", revision=MATH500_REVISION)
    problems = [json.loads(line) for line in open(path, encoding="utf-8")][: args.n]
    dev = np.load(replay.DATA / "math_dev.npz")
    row = {uid: i for i, uid in enumerate(dev["uid"].tolist())}
    fit = np.load(replay.DATA / "math_fit.npz")
    head = fit_prompt_side(fit["hidden"], fit["first_correct"], fit["cloud_tokens"]).head
    edge = EdgeModel()

    print(f"\n{'problem of MATH-500':42s} cosine of the states   s(x) stored   s(x) recomputed")
    cosines, gaps = [], []
    for problem in problems:
        stored = dev["hidden"][row["math500:test:" + problem["unique_id"]]].astype(np.float64)
        new = edge.prefill(problem["problem"]).hidden.astype(np.float64)
        cosines.append(float(stored @ new / np.linalg.norm(stored) / np.linalg.norm(new)))
        s_stored, s_new = float(head.risk(stored[None])[0]), float(head.risk(new[None])[0])
        gaps.append(abs(s_stored - s_new))
        print(f"{problem['unique_id']:42s} {cosines[-1]:20.6f} {s_stored:13.3f} {s_new:17.3f}")
    print(f"\n{len(problems)} problems: lowest cosine {min(cosines):.6f}, largest change of s(x) {max(gaps):.3f}")


if __name__ == "__main__":
    main()
