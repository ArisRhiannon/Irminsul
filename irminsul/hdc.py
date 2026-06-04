# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hyperdimensional Computing (HDC / VSA) substrate — the holographic core.

Faithful to HOLO_SPEC v1 (DIM=8192, byte-trigrams, seed "nito-hdc-v1"), so vectors are
**byte-identical** to that reference and interoperable across implementations and languages.
Pure bitwise: deterministic per-byte symbol vectors (SHA-256 expansion), circular shift for
position, XOR to bind, majority vote to bundle, Hamming for similarity. No model, no training,
no GPU. See SPEC.md.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, List

import numpy as np

DIM = 8192            # bits per hypervector
NGRAM = 3             # byte trigrams
SEED = "nito-hdc-v1"  # part of the cross-implementation spec — do not change lightly
_BYTES = DIM // 8


def _expand(seed: bytes) -> bytes:
    blocks, ctr = b"", 0
    while len(blocks) < _BYTES:
        blocks += hashlib.sha256(seed + ctr.to_bytes(4, "big")).digest()
        ctr += 1
    return blocks[:_BYTES]


class _Codebook:
    """Deterministic hypervector (unpacked bits, MSB-first) per byte value; 256, cached."""

    def __init__(self, seed: str = SEED):
        self._seed = seed.encode("utf-8")
        self._cache: dict = {}

    def of(self, b: int) -> np.ndarray:
        v = self._cache.get(b)
        if v is None:
            v = np.unpackbits(np.frombuffer(_expand(self._seed + bytes([b])), dtype=np.uint8))
            self._cache[b] = v
        return v


_BOOK = _Codebook()
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)  # byte popcount LUT


def encode_bits(text: str) -> np.ndarray:
    """Holographic bit-vector (uint8 0/1, length DIM) of ``text`` (any UTF-8)."""
    data = text.encode("utf-8") or b"\x00"
    grams = [data[i:i + NGRAM] for i in range(max(1, len(data) - NGRAM + 1))]
    acc = np.zeros(DIM, dtype=np.int32)
    for g in grams:
        gv = np.zeros(DIM, dtype=np.uint8)
        for pos, b in enumerate(g):
            gv ^= np.roll(_BOOK.of(b), pos)     # bind symbol with its position
        acc += gv                                # bundle (count set bits per dimension)
    return (2 * acc > len(grams)).astype(np.uint8)   # strict majority vote


def symbol(name: str) -> np.ndarray:
    """A deterministic role/label hypervector for ``name`` (used for fact/role binding)."""
    return encode_bits("\x01role:" + name)


def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """XOR binding — self-inverse: bind(bind(a, b), b) == a."""
    return np.bitwise_xor(a, b)


def bundle(vectors: Iterable[np.ndarray]) -> np.ndarray:
    """Majority-vote bundle of bit vectors (ties -> 0). Empty -> zero vector."""
    vectors = list(vectors)
    if not vectors:
        return np.zeros(DIM, dtype=np.uint8)
    acc = np.zeros(DIM, dtype=np.int32)
    for v in vectors:
        acc += v
    return (2 * acc > len(vectors)).astype(np.uint8)


def shift(v: np.ndarray, k: int = 1) -> np.ndarray:
    return np.roll(v, k)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.bitwise_xor(a, b).sum())


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1.0 == identical, ~0.5 == unrelated (random)."""
    return 1.0 - hamming(a, b) / DIM


def pack(v: np.ndarray) -> bytes:
    return np.packbits(v).tobytes()


def unpack(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))[:DIM]


def encode_hex(text: str) -> str:
    return pack(encode_bits(text)).hex()


def normalize(text: str) -> str:
    """Casefold + whitespace-collapse used *before* encoding for matching/recall/clustering, so
    surface variants ("Alice" vs "alice", extra spaces) share trigrams. This does NOT change the
    spec-pure ``encode_bits`` (used for conformance) — it's a matching-layer convenience."""
    return " ".join((text or "").casefold().split())


def encode_norm(text: str) -> np.ndarray:
    """Normalized holographic vector — what the memory/tree/retrieval layers compare on."""
    return encode_bits(normalize(text))


def matrix_similarity(query: np.ndarray, packed_matrix: np.ndarray) -> np.ndarray:
    """Vectorized similarity of one query bit-vector against a packed (N, DIM/8) uint8 matrix.
    Returns an (N,) float array of similarities. O(N·DIM/8) with a popcount LUT."""
    q = np.packbits(query)
    dist = _POP[np.bitwise_xor(packed_matrix, q)].sum(axis=1)
    return 1.0 - dist / DIM
