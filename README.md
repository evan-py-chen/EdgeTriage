<div align="center">

# EdgeTriage

**Beyond the Prompt Ceiling: Cost-Aware Edge-Cloud LLM Collaboration**

[![arXiv](https://img.shields.io/badge/arXiv-2602.00166-b31b1b.svg)](https://arxiv.org/abs/2602.00166)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab.svg)](https://www.python.org/)
[![CPU Demo](https://img.shields.io/badge/CPU%20demo-~30s-16a34a.svg)](#30-second-cpu-quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br/>

<img src="assets/demo.gif" width="100%" alt="Animation on 1,000 held-out MATH problems: a small model gives different answers to the same question; a router that sees only the question answers 81.6% correctly with 44% sent to the cloud; EdgeTriage checks whether several local answers agree and reaches 90.3% with the same 44%, above the prompt ceiling of 87.2%"/>

</div>

**EdgeTriage** treats local generation on a frozen small language model (SLM) as priced, on-demand evidence gathered only when its expected accuracy gain justifies its compute cost. Using just lightweight linear heads on the edge model's own frozen prefill and post-answer hidden states—with no external router model—EdgeTriage adapts online across per-call, per-token, and hardware-grounded dollar tariffs from a single fit per task.

---

## Why Two-Stage Value-of-Information Triage?

- **Breaking the pre-generation prompt ceiling:** Because a compact local model can succeed on some draws and fail on others for the same prompt, pre-generation prompt routers—even scaled well beyond the edge model itself—hit an irreducible accuracy ceiling.
- **One-shot batched verification from a shared KV cache:** Stage 1 reads the frozen prefill state `h(x)` to pick batch size `n(x) ∈ {0, 1, ..., K}` by expected value of sample information (`EVSI`): escalating hopeless prompts immediately (`n = 0`, zero wasted decoding), keeping easy prompts in one pass (`n = 1`), and decoding a parallel batch (`n ≥ 2`) only on borderline queries.
- **Strong cost–quality Pareto gains from one fit:** Across reasoning, code synthesis, trivia, and open-ended generation on diverse edge backbones, EdgeTriage preserves **98% of frontier cloud quality** at up to **2.6× lower dollar cost** and gains up to **+16.7 points** at matched spend over gigabyte-scale prompt routers and multi-sample cascades.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="EdgeTriage architecture overview"/>
</p>

---

## 30-Second CPU Quickstart

The reproduction script needs only `numpy` and `scipy`—**no GPU, model download, or API key required**.

```bash
git clone https://github.com/evan-py-chen/EdgeTriage.git
cd EdgeTriage
pip install numpy scipy

python reproduce_math.py
```

### Live Frozen Edge-Model Demo & Hidden-State Verification

```bash
pip install -r requirements.txt

python run_live.py --max-new-tokens 1024   # Algorithm 1 on live Qwen2.5-1.5B-Instruct (CPU/GPU)
python verify_states.py                    # Recompute stored h(x) from public weights (cos >= 0.9996)
```

`run_live.py` accepts `--billing {call,token}`, `--rho`, `--lam`, `--max-new-tokens` (`8192` default for GPU), and `--problem "..."`.

### Minimal Python API

```python
import numpy as np
from edgetriage import replay
from edgetriage.edge_model import EdgeModel
from edgetriage.fit import fit_answer_side, fit_prompt_side
from run_live import triage

fit_arr = np.load(replay.DATA / "math_fit.npz")
prompt = fit_prompt_side(fit_arr["hidden"], fit_arr["first_correct"], fit_arr["cloud_tokens"])
side = fit_answer_side(replay.load("dev"), prompt.head.risk(replay.load("dev").hidden))

edge = EdgeModel()  # frozen Qwen/Qwen2.5-1.5B-Instruct
rec = triage("Find the remainder when 2^100 + 3^100 is divided by 7.",
             edge, prompt, side, rho=100.0, lam=2e-3, billing="call", max_new_tokens=1024)
print(rec["n"], rec["decision"], rec["returned"])
```

---

## Reproduced Held-Out MATH Slice

This self-contained package includes the primary pair (**Qwen2.5-1.5B-Instruct** on the edge, **Claude Sonnet 5.5** in the cloud) on held-out MATH (`1,000` problems, `3` independent five-answer draws). Running `python reproduce_math.py` refits all heads, Stage-2 risk combiners, kernel references, and local-length heads from `data/` and reproduces all **11 of 11** paper values:

| Evaluation | Metric | Recomputed | Paper |
|---|---|---:|---:|
| **Baselines alone** | Edge alone, 1 answer | `46.9 ± 0.8` | `46.9 ± 0.8` |
| | Edge alone, 5 answers (majority) | `55.4 ± 1.2` | `55.4 ± 1.2` |
| | Cloud alone | `98.3` | `98.3` |
| **Share mode** (19 cloud shares) | `EdgeTriage-1` (local answers/req) | **`80.9 ± 0.4`** (`0.5`) | `80.9 ± 0.4` (`0.5`) |
| | `EdgeTriage-3` (local answers/req) | **`85.3 ± 0.5`** (`2.0`) | `85.3 ± 0.5` (`2.0`) |
| | `EdgeTriage-5` (local answers/req) | **`87.2 ± 0.6`** (`3.4`) | `87.2 ± 0.6` (`3.4`) |
| **Price mode** (equal cost, ρ ∈ {100, 200, 500, 1000}) | `EdgeTriage`, per call | **`83.5 ± 0.8`** | `83.5 ± 0.8` |
| | `EdgeTriage`, per token | **`81.9 ± 0.7`** | `81.9 ± 0.7` |

*Scope & data note:* This repository covers the method on MATH (symbolic verification). For other benchmarks, answer-head free-text verification, non-Qwen edge backbones, dollar tariffs, and multi-turn workflows, see the [paper](https://arxiv.org/abs/2602.00166). Stored arrays contain hidden states, answer equivalence IDs, token counts, and `Math-Verify` full-response grades (no benchmark text or responses are redistributed). Problem IDs map to `HuggingFaceH4/MATH-500` (revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`) and `DigitalLearningGmbH/MATH-lighteval` (revision `0530c78699ea5e8eb5530600900e1f328b48acad`). Note that `Math-Verify` grades the full response, so `352` of `15,000` unboxed held-out local answers count as correct (`answer_id = -1`, never agreeing with another answer).

---

## Repository Structure

```text
EdgeTriage/
├── edgetriage/
│   ├── edge_model.py    # Frozen Qwen2.5-1.5B prefill h(x) and shared-KV batched decoding
│   ├── heads.py         # Prompt risk head, log-token ridge heads, Stage-2 risk combiner
│   ├── price_mode.py    # Bellman VoI two-stage policy and 1D kernel EVSI surplus
│   ├── share_mode.py    # Dual-budget quantile-band mode (EdgeTriage-k)
│   ├── evidence.py      # Final-answer extraction, cleaning, equivalence grouping, majority vote
│   ├── fit.py           # Offline fit of prompt-side and answer-side estimators
│   └── replay.py        # Cost/frontier replay on stored per-request arrays
├── data/                # Numeric arrays: math_fit (5,452), math_dev (1,500), math_heldout (1,000×3)
├── examples/            # Five sample problems for run_live.py
├── assets/              # README demo animation and architecture overview
├── reproduce_math.py    # Reproduces all 11 held-out MATH paper values in ~30s on CPU
├── run_live.py          # Runs Algorithm 1 end-to-end on live frozen Qwen2.5-1.5B-Instruct
└── verify_states.py     # Recomputes stored h(x) states from public model weights
```

---

## Citation

```bibtex
@article{chen2026edgetriage,
  title={Beyond the Prompt Ceiling: Cost-Aware Edge-Cloud LLM Collaboration},
  author={Chen, Evan and Fang, Wenzhi and Wang, Shiqiang and Wu, Liang and Brinton, Christopher},
  journal={arXiv preprint arXiv:2602.00166},
  year={2026}
}
```
