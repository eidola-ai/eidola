"""The health check's inputs and measures (see `health_check.py`).

Token ids come from the checkpoint's own tokenizer (`Qwen4Tokenizer` in its
`tokenization_qwen4.py`, a tiktoken BPE), loaded only after its files are
checked against the recorded hashes.
"""

from __future__ import annotations

from pathlib import Path

import torch

from . import st, upstream

LICENSE_TOKENS = 1024
FLOOR = 0.99
# Past this many positions a sparse-attention query no longer reads every
# earlier position (budget 2048 plus the unfinished group).
SPARSE_FROM = 2052
LONG_TOKENS = 2600
QUESTION = "What is the capital of France? Answer with one word."
ANSWER = "Paris"
REPLY_TOKENS = 16


def tokenizer(directory: Path):
    from transformers import AutoTokenizer

    for name in ("tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model"):
        upstream.check_file(directory / name)
    tok = AutoTokenizer.from_pretrained(str(directory), trust_remote_code=True)
    assert type(tok).__name__ == "Qwen4Tokenizer", type(tok).__name__
    return tok


def _ids(x) -> list[int]:
    if hasattr(x, "keys"):
        x = x["input_ids"]
    return list(x[0]) if x and isinstance(x[0], list) else list(x)


def sequences(directory: Path) -> dict[str, list[int]]:
    """Token sequences of the checks.

    - `license`: the first 1,024 tokens of the checkpoint's `LICENSE`;
    - `long`: the licence's first 1,024 tokens, an `<|endoftext|>` (the n-gram
      reset), then the whole licence again, cut at 2,600 tokens, so queries
      past the reset select and attend across it;
    - `capital`: the question as one user turn, thinking off, with the
      generation prompt, rendered by the checkpoint's own encoder.
    """
    tok = tokenizer(directory)
    text = (directory / "LICENSE").read_text()
    lic = tok.tokenize_segment(text, allow_special=False)
    eos = tok.special_tokens["<|endoftext|>"]
    long = (lic[:LICENSE_TOKENS] + [eos] + lic)[:LONG_TOKENS]
    assert len(lic) >= LICENSE_TOKENS and len(long) == LONG_TOKENS and LICENSE_TOKENS < SPARSE_FROM < LONG_TOKENS
    prompt = _ids(
        tok.apply_chat_template(
            [{"role": "user", "content": QUESTION}], add_generation_prompt=True, tokenize=True, enable_thinking=False
        )
    )
    stops = [tok.special_tokens["<|im_end|>"], eos]
    return {
        "license.tokens": lic[:LICENSE_TOKENS],
        "long.tokens": long,
        "long.reset": [LICENSE_TOKENS],
        "capital.prompt": prompt,
        "capital.stop": stops,
        "capital.answer": tok.tokenize_segment(ANSWER, allow_special=False),
    }


def accuracy(top1: list[int], tokens: list[int], start: int = 0, skip: tuple[int, ...] = ()) -> float:
    """The share of positions `i >= start` (bar `skip`) whose most likely next
    token is `tokens[i + 1]`."""
    at = [i for i in range(start, len(tokens) - 1) if i not in skip]
    return sum(top1[i] == tokens[i + 1] for i in at) / len(at)


def long_skip(seq: dict) -> tuple[int, ...]:
    """The long passage's positions not scored: the one predicting the reset
    token and the reset token's own."""
    r = seq["long.reset"][0]
    return (r - 1, r)


@torch.no_grad()
def greedy(model, prompt: list[int], stops: list[int], device: str = "cpu") -> list[int]:
    out = model.model(input_ids=torch.tensor([prompt], device=device), use_cache=True)
    cache, reply = out.past_key_values, []
    for _ in range(REPLY_TOKENS):
        logits = model.lm_head(out.last_hidden_state[:, -1:])[0, 0].float().cpu()
        t = int((logits == logits.max()).nonzero()[0])
        reply.append(t)
        if t in stops:
            break
        out = model.model(input_ids=torch.tensor([[t]], device=device), cache=cache, use_cache=True)
        cache = out.past_key_values
    return reply


def decode(directory: Path, ids: list[int]) -> str:
    return tokenizer(directory).decode(ids, skip_special_tokens=False)


def write(directory: Path, name: str, tensors: dict) -> Path:
    out = directory / "golden" / name
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    st.write_file(tmp, tensors)
    tmp.replace(out)
    return out
