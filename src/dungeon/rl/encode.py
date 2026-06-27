"""The agent's text-encoder head: prose -> fixed-width feature vector.

Per spec Component #2, the agent's observation head must match the conveyor's
output modality. The conveyor emits prose; this is the matching text head. It is a
hashed bag of uni- and bi-grams: deterministic (CRC32, so it is stable across
processes unlike Python's salted ``hash``), cheap, and trainable-policy-friendly.

Bigrams matter: they bind a kind word to its direction word ("monster east"), so a
linear policy can recover "which thing is which way" that a pure unigram bag loses.
"""

import re
import zlib

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def encode_prose(text: str, dim: int = 128) -> np.ndarray:
    """Hash uni/bi-grams of ``text`` into an L2-normalized ``dim``-vector."""

    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    for tok in tokens:
        vec[zlib.crc32(tok.encode()) % dim] += 1.0
    for a, b in zip(tokens, tokens[1:], strict=False):
        vec[zlib.crc32(f"{a} {b}".encode()) % dim] += 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec
