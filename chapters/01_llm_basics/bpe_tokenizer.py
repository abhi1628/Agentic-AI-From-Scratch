"""Byte-pair encoding (BPE), the tokenizer family used by GPT, Llama, Qwen and Claude, in about 70 lines.

Start from single bytes. Repeatedly find the most frequent adjacent pair and merge
it into a new token. After enough merges, common words become single tokens and
rare words split into pieces. That is why "unbelievable" may cost 3 tokens and
"the" costs 1, and why token counts, not word counts, decide cost and context.

Like real tokenizers, text is first split into word-sized chunks (a word keeps its
leading space), and merges never cross a chunk boundary.
"""

from __future__ import annotations

import re
from collections import Counter

CHUNK = re.compile(r" ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+")


def _chunks(text: str) -> list[list[int]]:
    return [list(c.encode("utf-8")) for c in CHUNK.findall(text)]


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, num_merges: int) -> list[tuple[int, int]]:
    chunks = _chunks(text)
    merges: list[tuple[int, int]] = []
    for k in range(num_merges):
        pairs: Counter[tuple[int, int]] = Counter()
        for c in chunks:
            pairs.update(zip(c, c[1:], strict=False))
        if not pairs:
            break
        best, count = pairs.most_common(1)[0]
        if count < 2:
            break
        merges.append(best)
        chunks = [_merge(c, best, 256 + k) for c in chunks]
    return merges


def encode(text: str, merges: list[tuple[int, int]]) -> list[int]:
    out = []
    for c in _chunks(text):
        for k, pair in enumerate(merges):
            c = _merge(c, pair, 256 + k)
        out += c
    return out


def vocab(merges: list[tuple[int, int]]) -> dict[int, bytes]:
    v = {i: bytes([i]) for i in range(256)}
    for k, (a, b) in enumerate(merges):
        v[256 + k] = v[a] + v[b]
    return v


def decode(ids: list[int], merges: list[tuple[int, int]]) -> str:
    v = vocab(merges)
    return b"".join(v[i] for i in ids).decode("utf-8", errors="replace")


if __name__ == "__main__":
    corpus = (
        "the student designs the system. the students design systems. the designer tests the design. "
        "an agent uses tools. agents use tools to act. the agent acts, observes and thinks. " * 20
    )
    merges = train_bpe(corpus, num_merges=60)
    v = vocab(merges)
    for sample in ("the agents design tools", "the designers redesign toolkits"):
        ids = encode(sample, merges)
        print(f"{sample!r}: {len(sample.encode())} bytes -> {len(ids)} tokens:", [v[i].decode(errors="replace") for i in ids])
        assert decode(ids, merges) == sample
