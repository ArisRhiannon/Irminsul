# SPDX-License-Identifier: AGPL-3.0-or-later
"""Episodic memory — the raw "what happened" layer. Each item is one holographic vector;
recall is a single vectorized Hamming scan (popcount LUT) over a packed matrix, so it scales
to tens of thousands of items. Thread-safe writes, optional sqlite persistence, time decay."""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .hdc import DIM, encode_norm, matrix_similarity, pack, unpack


@dataclass
class Recall:
    text: str
    score: float
    similarity: float
    ts: float
    id: int


class EpisodicMemory:
    """HDC associative memory. ``remember`` stores text+vector; ``recall`` returns the most
    similar items (similarity leads, recency breaks ties)."""

    def __init__(self, path: str = ":memory:", half_life_days: float = 14.0):
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.half_life = max(1.0, half_life_days) * 86400.0
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "scope TEXT, text TEXT, vec BLOB, ts REAL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_ep_scope ON episodes(scope)")
        self.db.commit()
        self._cache: dict = {}     # scope -> dict(ids, texts, ts, rows[list packed], mat)
        for sid, scope, text, vec, ts in self.db.execute(
                "SELECT id, scope, text, vec, ts FROM episodes"):
            self._cache_add(scope, text, np.frombuffer(vec, dtype=np.uint8), ts, sid)

    def _cache_add(self, scope, text, packed, ts, sid):
        c = self._cache.setdefault(str(scope), {"ids": [], "texts": [], "ts": [], "rows": [], "mat": None})
        c["ids"].append(sid); c["texts"].append(text); c["ts"].append(ts)
        c["rows"].append(packed); c["mat"] = None

    def remember(self, text: str, scope: str = "default", ts: Optional[float] = None) -> int:
        ts = time.time() if ts is None else ts
        packed = np.packbits(encode_norm(text))
        with self._lock:
            cur = self.db.execute("INSERT INTO episodes(scope, text, vec, ts) VALUES(?,?,?,?)",
                                  (str(scope), text, packed.tobytes(), ts))
            self.db.commit()
            sid = cur.lastrowid
            self._cache_add(scope, text, packed, ts, sid)
        return sid

    def recall(self, query: str, scope: str = "default", k: int = 5,
               now: Optional[float] = None) -> List[Recall]:
        c = self._cache.get(str(scope))
        if not c or not c["texts"]:
            return []
        now = time.time() if now is None else now
        if c["mat"] is None:
            c["mat"] = np.vstack(c["rows"])
        sims = matrix_similarity(encode_norm(query), c["mat"])
        recency = 0.5 ** ((now - np.asarray(c["ts"])) / self.half_life)
        score = sims + 0.05 * recency
        idx = np.argsort(-score, kind="stable")[:k]
        return [Recall(c["texts"][i], float(score[i]), float(sims[i]), float(c["ts"][i]), int(c["ids"][i]))
                for i in idx]

    def vectors(self, scope: str = "default"):
        """(ids, texts, ts, unpacked-vectors) for a scope — used by the consolidation tree."""
        c = self._cache.get(str(scope))
        if not c:
            return [], [], [], []
        return (list(c["ids"]), list(c["texts"]), list(c["ts"]),
                [unpack(p.tobytes()) for p in c["rows"]])

    def count(self, scope: Optional[str] = None) -> int:
        if scope is None:
            return self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        c = self._cache.get(str(scope))
        return len(c["texts"]) if c else 0

    def scopes(self) -> List[str]:
        return list(self._cache.keys())

    def close(self):
        self.db.close()
