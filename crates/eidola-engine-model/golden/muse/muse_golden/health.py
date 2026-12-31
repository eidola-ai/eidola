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
# The first position whose sliding-window queries no longer read position 0.
WINDOW_FROM = 2048
FLOOR = 0.99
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
      make 1,024 tokens, `<|end_of_text|>`, then the licence again, 2,600 tokens
      in all, so the last positions are past the sliding window;
    - `capital`: the question as one user turn at the lowest reasoning effort,
      with the generation prompt, rendered by the checkpoint's own template.
    """
    tok = tokenizer(directory)
    lic = tok.encode((directory / "LICENSE").read_text(), add_special_tokens=False)
    bos, eos, eot = (tok.convert_tokens_to_ids(t) for t in ("<|begin_of_text|>", "<|end_of_text|>", "<|eot|>"))
    long = ([bos] + lic[: LICENSE_TOKENS - 1] + [eos] + lic)[:LONG_TOKENS]
    assert len(long) == LONG_TOKENS and LICENSE_TOKENS < WINDOW_FROM < LONG_TOKENS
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


def accuracy(top1: list[int], tokens: list[int], rows: range, skip: tuple[int, ...] = ()) -> float:
    """The share of positions of `rows` (bar `skip`) whose most likely next
    token is `tokens[i + 1]`."""
    at = [i for i in rows if i not in skip and i + 1 < len(tokens)]
    return sum(top1[i] == tokens[i + 1] for i in at) / len(at)


def scores(top1: list[int], seq: dict) -> dict[str, float]:
    """The passage's three measures. The positions predicting and holding the
    `<|end_of_text|>` are not scored."""
    tokens, r = seq["long.tokens"], seq["long.reset"][0]
    skip = (r - 1, r)
    return {
        "licence": accuracy(top1, tokens, range(LICENSE_TOKENS), skip),
        "whole passage": accuracy(top1, tokens, range(LONG_TOKENS), skip),
        "past the window": accuracy(top1, tokens, range(WINDOW_FROM, LONG_TOKENS), skip),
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
