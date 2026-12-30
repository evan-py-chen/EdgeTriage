"""The frozen edge model: prompt prefill, the hidden state h(x), and local answers decoded from the prefill cache.

Needs torch and transformers. No weight of the model is changed.

    edge = EdgeModel()                      # Qwen2.5-1.5B-Instruct
    pre = edge.prefill(problem)             # one pass over the prompt: pre.hidden is h(x)
    answers = edge.answers(pre, n=3)        # n sampled answers, decoded in one batch from the cached prompt
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
HELP_LINE = "I need external assistance."
# The mathematics prompt of the edge model (Appendix A.3 of the paper). The sentence that offers a help line is part of the
# shared prompt template. The frozen model does not take it: the first token of the help line is masked at the
# first decoded position, so no local answer starts with the help line.
# The further edge models of Appendix D.3 (Qwen3.5-0.8B, Qwen3.5-2B, SmolLM2-1.7B) omit this sentence and token mask.
PROMPT = ("Solve the problem. Reason step by step and put the final answer in \\boxed{{}}.\n"
          "If you are not confident you can solve it correctly, reply with exactly this line instead: {help_line}\n\n"
          "Problem: {problem}")
# The sampling settings of the model card (Appendix A.1): every local answer is a sample, and answer i has seed i.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1}
MAX_NEW_TOKENS = 8192


@dataclass
class Prefill:
    input_ids: torch.Tensor      # [1, T] the prompt tokens
    hidden: np.ndarray           # [m] h(x): last layer, after the final norm, at the last prompt token
    logits: torch.Tensor         # [vocabulary] next-token logits at the last prompt token
    cache: object                # the key-value cache of the prompt


class EdgeModel:
    def __init__(self, name: str = MODEL, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(self.device).float().eval()    # 32-bit weights
        self.banned_first = self.tokenizer(HELP_LINE, add_special_tokens=False).input_ids[0]
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda"))

    @torch.no_grad()
    def prefill(self, problem: str) -> Prefill:
        """One forward pass over the prompt. It yields h(x) for the heads and the cache for decoding."""
        messages = [{"role": "user", "content": PROMPT.format(help_line=HELP_LINE, problem=problem)}]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        ids = (ids if isinstance(ids, torch.Tensor) else ids["input_ids"]).to(self.device)
        with self._autocast():
            out = self.model(input_ids=ids, use_cache=True, output_hidden_states=True)
        return Prefill(ids, out.hidden_states[-1][0, -1].float().cpu().numpy(), out.logits[0, -1].float(),
                       out.past_key_values)

    @torch.no_grad()
    def answers(self, pre: Prefill, n: int, seed: int = 0, max_new_tokens: int = MAX_NEW_TOKENS) -> list[dict]:
        """n local answers of one request, decoded in one batch from the cached prompt.

        Returns [{"text", "tokens"}], where tokens is the number of decoded tokens.
        """
        warp = LogitsProcessorList([RepetitionPenaltyLogitsProcessor(SAMPLING["repetition_penalty"]),
                                    TemperatureLogitsWarper(SAMPLING["temperature"]),
                                    TopKLogitsWarper(SAMPLING["top_k"]), TopPLogitsWarper(SAMPLING["top_p"])])
        rngs = [torch.Generator(device=self.device).manual_seed(seed + i) for i in range(n)]    # one seed for each answer
        cache = _repeat_cache(pre.cache, n)
        seen = pre.input_ids.repeat(n, 1)
        logits = pre.logits.repeat(n, 1)
        logits[:, self.banned_first] = -float("inf")           # no answer starts with the help line
        out = [[] for _ in range(n)]
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        for _ in range(max_new_tokens):
            probs = torch.softmax(warp(seen, logits), dim=-1)
            token = torch.stack([torch.multinomial(probs[i], 1, generator=rngs[i]) for i in range(n)])
            for i in torch.nonzero(alive).flatten().tolist():
                if token[i, 0].item() in self.stop_ids:
                    alive[i] = False
                else:
                    out[i].append(token[i, 0].item())
            if not alive.any():
                break
            seen = torch.cat([seen, token], dim=1)
            with self._autocast():
                step = self.model(input_ids=token, past_key_values=cache, use_cache=True)
            logits, cache = step.logits[:, -1].float(), step.past_key_values
        return [{"text": self.tokenizer.decode(ids, skip_special_tokens=True), "tokens": len(ids)} for ids in out]


def _repeat_cache(cache, n: int):
    """A copy of the prompt cache for a batch of n answers."""
    import copy

    cache = copy.deepcopy(cache)
    if n > 1:
        cache.batch_repeat_interleave(n)
    return cache
