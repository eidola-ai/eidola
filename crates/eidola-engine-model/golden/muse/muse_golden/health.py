"""The health check's inputs and measures (see `health_check.py`).

Token ids come from the checkpoint's own `tokenizer.json` and chat template,
read by the pinned Transformers and Jinja after their files are checked.
"""

from __future__ import annotations

from pathlib import Path

import torch

from . import st, upstream

LICENSE_TOKENS = 1024
LONG_TOKENS = 2600
# Next-token accuracy over text the passage already holds, and over text it
# does not. The second is a regression bound under this forward's own
# measurement (0.957 and 0.966).
COPIED, RECALLED = 0.99, 0.94
QUESTION = "What is the capital of France? Answer with one word."
# The reply's visible message, after any private reasoning.
ANSWER = " to=user<|message|>Paris"
REPLY_TOKENS = 160
# The template writes a date into the system message.
DATE = "2026-12-01"


def tokenizer(directory: Path):
    from transformers import PreTrainedTokenizerFast

    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        upstream.check_file("nvfp4", directory / name)
    return PreTrainedTokenizerFast.from_pretrained(str(directory))


def sequences(directory: Path) -> dict[str, list[int]]:
    """Token sequences of the checks.

    - `long`: `<|begin_of_text|>`, the checkpoint's `LICENSE` cut so that both
      make 1,024 tokens, `<|end_of_text|>`, then the licence from its start,
      2,600 tokens in all: a copy of what came before up to position 2,047,
      then text not seen yet, past the sliding window;
    - `capital`: the question as one user turn at the lowest reasoning effort,
      with the generation prompt, rendered by the checkpoint's own template.
    """
    tok = tokenizer(directory)
    lic = tok.encode((directory / "LICENSE").read_text(), add_special_tokens=False)
    bos, eos, eot = (tok.convert_tokens_to_ids(t) for t in ("<|begin_of_text|>", "<|end_of_text|>", "<|eot|>"))
    long = ([bos] + lic[: LICENSE_TOKENS - 1] + [eos] + lic)[:LONG_TOKENS]
    assert len(long) == LONG_TOKENS and 2 * LICENSE_TOKENS < LONG_TOKENS
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": QUESTION}], add_generation_prompt=True, tokenize=False,
        reasoning_effort="low", current_date=DATE,
    )
    return {
        "long.tokens": long,
        "long.reset": [LICENSE_TOKENS],
        "capital.prompt": tok.encode(prompt, add_special_tokens=False),
        "capital.stop": [eot, eos],
        "capital.answer": tok.encode(ANSWER, add_special_tokens=False),
    }


def scores(top1: list[int], seq: dict) -> dict[str, tuple[float, float]]:
    """Each region's accuracy and floor. Row `i` predicts token `i + 1`; the
    rows predicting the `<|end_of_text|>` and the licence's second start are
    not scored."""
    tokens, r = seq["long.tokens"], seq["long.reset"][0]

    def accuracy(lo: int, hi: int) -> float:
        return sum(top1[i] == tokens[i + 1] for i in range(lo, hi)) / (hi - lo)

    return {
        "recalled, first": (accuracy(0, r - 1), RECALLED),
        "copied": (accuracy(r + 1, 2 * r - 1), COPIED),
        "recalled, past the window": (accuracy(2 * r, LONG_TOKENS - 1), RECALLED),
    }


def i32(v) -> tuple:
    return st.entry(torch.as_tensor(v).to(torch.int32).contiguous())


def write(directory: Path, name: str, tensors: dict) -> Path:
    out = directory / name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    st.write_file(tmp, tensors)
    tmp.replace(out)
    return out
