"""The evidence Z_n of n local answers when final answers can be compared symbolically (Section 3.2, Appendix A.4).

Two answers agree when their final answers are the same text after a light cleaning. The selected answer is the
majority answer, the agreement a(x) is the share of the n answers that give it, and a tie goes to the answer that
was written first. An answer with no final answer agrees with no other answer.
"""
from __future__ import annotations

import re
from decimal import Decimal

import numpy as np

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


# ---------------------------------------------------------------------------------------------------------------
# From the text of an answer to its final answer
# ---------------------------------------------------------------------------------------------------------------

def last_boxed(text: str | None) -> str | None:
    """The content of the last \\boxed{...} of a response, with nested braces, or None."""
    i = (text or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1] if depth == 0 else None


def final_answer(response: str | None) -> str | None:
    """The cleaned final answer of a mathematics response: no spaces, no LaTeX spacing commands, and a number with
    no dollar sign, percent sign or thousands separator. None when the response has no boxed answer."""
    a = last_boxed(response)
    if a is None:
        return None
    a = re.sub(r"\\(left|right|!|,|;|:|displaystyle)", "", a).replace("dfrac", "frac").replace("tfrac", "frac")
    a = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", a)
    a = re.sub(r"\s+", "", a).rstrip(".").replace("^{\\circ}", "").replace("^\\circ", "")
    b = a
    for mark in ("\\$", "$", "{,}", ",", "\\%", "%"):
        b = b.replace(mark, "")
    if _NUMBER.fullmatch(b):
        v = Decimal(b)
        return "0" if v == 0 else format(v.normalize(), "f")
    return a


def group_ids(final_answers: list) -> np.ndarray:
    """Integer ids of final answers in the order of their first appearance; -1 for a missing final answer."""
    seen: dict = {}
    return np.array([-1 if a is None else seen.setdefault(a, len(seen)) for a in final_answers], int)


# ---------------------------------------------------------------------------------------------------------------
# Majority and agreement
# ---------------------------------------------------------------------------------------------------------------

def majority(answer_id: np.ndarray) -> tuple[int, float]:
    """(index of the selected answer, agreement a(x)) of the answers of one request.

    answer_id: [n] ids of the final answers (-1: none). The selected answer is the first one that gives the most
    common final answer. With no final answer at all, the first answer is selected and the agreement is 0.
    """
    ids = np.asarray(answer_id)
    given = ids[ids >= 0]
    if len(given) == 0:
        return 0, 0.0
    counts = np.bincount(given)
    top = counts.max()
    index = int(np.nonzero((ids >= 0) & (counts[np.maximum(ids, 0)] == top))[0][0])
    return index, float(top) / len(ids)


def vote(answer_id: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(selected index [N], agreement [N]) of the first n stored answers of every request. answer_id: [N, K]."""
    out = [majority(row[:n]) for row in np.asarray(answer_id)]
    return np.array([i for i, _ in out], int), np.array([a for _, a in out], float)
