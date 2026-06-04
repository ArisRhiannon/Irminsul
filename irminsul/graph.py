# SPDX-License-Identifier: AGPL-3.0-or-later
"""Role-filler fact graph (the VSA "frontier" side). Facts are encoded by binding roles to
fillers; XOR is self-inverse, so a fact is reversible by its parts — you can ask "what is the
OBJECT of (SUBJECT, RELATION)?" by *unbinding*, no LLM required. Entities are anchored through a
pluggable EntityResolver so a fact stays stable across aliases/languages.

Exact lookups go through SQL (reliable, deterministic); ``recall_object`` is the analogical HDC
path that cleans up a probe against known fillers."""
from __future__ import annotations

import sqlite3
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from . import immunity
from .entities import DefaultEntityResolver, EntityResolver
from .hdc import bind, bundle, encode_bits, similarity, symbol

_R_SUBJ, _R_REL, _R_OBJ = symbol("subject"), symbol("relation"), symbol("object")


def fact_vector(subject: str, relation: str, obj: str) -> np.ndarray:
    return bind(_R_SUBJ, encode_bits(subject)) ^ bind(_R_REL, encode_bits(relation)) ^ bind(_R_OBJ, encode_bits(obj))


def unbind_object(fact_vec: np.ndarray, subject: str, relation: str) -> np.ndarray:
    """Recover (approximately) the object filler from a fact vector and its known S, R."""
    probe = fact_vec ^ bind(_R_SUBJ, encode_bits(subject)) ^ bind(_R_REL, encode_bits(relation))
    return probe ^ _R_OBJ


class FactGraph:
    def __init__(self, path: str = ":memory:", resolver: Optional[EntityResolver] = None):
        self._lock = threading.Lock()
        self.resolver = resolver or DefaultEntityResolver()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS irminsul_facts(scope TEXT, src TEXT, relation TEXT, dst TEXT, "
            "evidence REAL, ts REAL, UNIQUE(scope, src, relation, dst))")
        self.db.commit()

    def add_fact(self, subject: str, relation: str, obj: str, scope: str = "default",
                 ts: Optional[float] = None) -> bool:
        if not (immunity.safe_to_learn(subject) and immunity.safe_to_learn(obj)):
            return False
        s, r, o = self.resolver.resolve(subject), " ".join(relation.lower().split()), self.resolver.resolve(obj)
        ts = time.time() if ts is None else ts
        with self._lock:
            self.db.execute(
                "INSERT INTO irminsul_facts(scope, src, relation, dst, evidence, ts) VALUES(?,?,?,?,1,?) "
                "ON CONFLICT(scope, src, relation, dst) DO UPDATE SET evidence=evidence+1, ts=excluded.ts",
                (str(scope), s, r, o, ts))
            self.db.commit()
        return True

    def ask(self, subject: str, relation: str, scope: str = "default") -> List[Tuple[str, float]]:
        """Exact, reliable lookup: returns [(object, evidence)] strongest first."""
        s, r = self.resolver.resolve(subject), " ".join(relation.lower().split())
        return [(row[0], row[1]) for row in self.db.execute(
            "SELECT dst, evidence FROM irminsul_facts WHERE scope=? AND src=? AND relation=? "
            "ORDER BY evidence DESC", (str(scope), s, r)).fetchall()]

    def recall_object(self, subject: str, relation: str, scope: str = "default") -> Optional[str]:
        """Analogical HDC path: bundle every fact into one vector, unbind the (subject, relation)
        probe to leave ~the object filler, then clean it up against the known objects in scope.
        This is the VSA cleanup-memory mechanism (works best for modest fact counts)."""
        s, r = self.resolver.resolve(subject), " ".join(relation.lower().split())
        rows = self.db.execute(
            "SELECT src, relation, dst FROM irminsul_facts WHERE scope=?", (str(scope),)).fetchall()
        if not rows:
            return None
        memory = bundle([fact_vector(a, b, c) for a, b, c in rows])
        probe = memory ^ bind(_R_SUBJ, encode_bits(s)) ^ bind(_R_REL, encode_bits(r))
        recovered = probe ^ _R_OBJ
        objs = {c for _, _, c in rows}
        return max(objs, key=lambda o: similarity(recovered, encode_bits(o)))

    def facts(self, scope: str = "default"):
        return [tuple(r) for r in self.db.execute(
            "SELECT src, relation, dst, evidence FROM irminsul_facts WHERE scope=? ORDER BY evidence DESC",
            (str(scope),)).fetchall()]

    def reset(self, scope: str = "default"):
        with self._lock:
            self.db.execute("DELETE FROM irminsul_facts WHERE scope=?", (str(scope),))
            self.db.commit()

    def close(self):
        self.db.close()
