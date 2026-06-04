# SPDX-License-Identifier: AGPL-3.0-or-later
"""Irminsul — the knowledge tree. Condenses raw episodic memory into a compact, bounded set of
*branches* (holographic prototypes) via deterministic incremental leader-clustering, with
decay/merge/reinforce so the tree stays small instead of growing forever.

The event ledger is the source of truth: ``current_tree = replay(events)`` — auditable,
reversible, exportable. Branches store only member *hashes* (traceability, not raw text) plus a
representative label for surfacing. Immunity-unsafe text is never consolidated."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import immunity
from .hdc import DIM, bundle, encode_norm, pack, similarity, unpack

VERSION = "irminsul-tree-v1"


def _hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


@dataclass
class Branch:
    branch_id: str
    label: str                       # representative member text (for surfacing)
    vec: np.ndarray                  # bundled prototype (majority vote of members)
    evidence: float                  # number of consistent supporting episodes
    volatility: float                # spread of members around the prototype (0 = tight)
    member_hashes: List[str] = field(default_factory=list)
    ts: float = 0.0
    last_reinforced: float = 0.0

    def summary(self) -> dict:
        return {"branch_id": self.branch_id, "label": self.label,
                "evidence": round(self.evidence, 2), "volatility": round(self.volatility, 3),
                "members": len(self.member_hashes), "last_reinforced": self.last_reinforced}


@dataclass
class GrowReport:
    scope: str
    branches: int
    added: int
    merged: int
    decayed: int
    top: List[dict] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"Irminsul grow (scope={self.scope}): {self.branches} branches "
                 f"(+{self.added} new, ~{self.merged} merged, -{self.decayed} decayed)"]
        for b in self.top:
            lines.append(f"  • {b['label'][:60]!r}  evidence {b['evidence']}  vol {b['volatility']}")
        return "\n".join(lines)


class Irminsul:
    """Deterministic knowledge consolidation over an append-only event ledger."""

    def __init__(self, path: str = ":memory:", tau: float = 0.62, merge_tau: float = 0.85,
                 half_life_days: float = 30.0, min_evidence: float = 1.0):
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.tau = tau                       # absorb into a branch if similarity >= tau
        self.merge_tau = merge_tau           # merge two branches if similarity >= merge_tau
        self.half_life = max(1.0, half_life_days) * 86400.0
        self.min_evidence = min_evidence
        self._init_schema()

    def _init_schema(self):
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS irminsul_events(
          id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, scope TEXT, op TEXT, payload TEXT, version TEXT);
        CREATE TABLE IF NOT EXISTS irminsul_branches(
          branch_id TEXT PRIMARY KEY, scope TEXT, label TEXT, concept_vec BLOB,
          evidence REAL, volatility REAL, member_hashes TEXT, ts REAL, last_reinforced REAL, version TEXT);
        CREATE TABLE IF NOT EXISTS irminsul_snapshots(
          id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, scope TEXT, stats TEXT, version TEXT);
        CREATE INDEX IF NOT EXISTS ix_ev_scope ON irminsul_events(scope);
        CREATE INDEX IF NOT EXISTS ix_br_scope ON irminsul_branches(scope);
        """)
        self.db.commit()

    # ---- ingest (ledger append; shadow-safe, learns nothing until grow) ----
    def ingest(self, text: str, scope: str = "default", ts: Optional[float] = None) -> bool:
        """Record an episode as a consolidation event. Returns False if immunity blocked it."""
        if not immunity.safe_to_learn(text):
            return False
        ts = time.time() if ts is None else ts
        payload = json.dumps({"text": text, "ts": ts, "h": _hash(text)})
        with self._lock:
            self.db.execute(
                "INSERT INTO irminsul_events(ts, scope, op, payload, version) VALUES(?,?,?,?,?)",
                (ts, str(scope), "ingest", payload, VERSION))
            self.db.commit()
        return True

    def _events(self, scope: str):
        return self.db.execute(
            "SELECT op, payload FROM irminsul_events WHERE scope=? ORDER BY id ASC",
            (str(scope),)).fetchall()

    # ---- deterministic reconstruction ----
    def _replay(self, scope: str, now: float) -> List[Branch]:
        """Rebuild the branch set from the event log: leader-cluster, merge, decay. Pure given
        (events, now) -> identical tree every time."""
        members: List[dict] = []
        for op, payload in self._events(scope):
            if op != "ingest":
                continue
            p = json.loads(payload)
            members.append({"text": p["text"], "ts": p["ts"], "h": p["h"],
                            "vec": encode_norm(p["text"])})

        branches: List[Branch] = []

        def rebuild(b: Branch, mem: List[dict]):
            b.vec = bundle([m["vec"] for m in mem])
            b.evidence = float(len(mem))
            sims = [similarity(m["vec"], b.vec) for m in mem]
            b.volatility = round(1.0 - (sum(sims) / len(sims)), 3) if sims else 0.0
            b.member_hashes = [m["h"] for m in mem]
            b.last_reinforced = max(m["ts"] for m in mem)
            b.ts = min(m["ts"] for m in mem)
            # representative label: member closest to the prototype
            b.label = max(mem, key=lambda m: similarity(m["vec"], b.vec))["text"]

        bmembers: List[List[dict]] = []
        for m in members:                                  # leader clustering (deterministic order)
            best_i, best_sim = -1, -1.0
            for i, b in enumerate(branches):
                s = similarity(m["vec"], b.vec)
                if s > best_sim:
                    best_i, best_sim = i, s
            if best_i >= 0 and best_sim >= self.tau:
                bmembers[best_i].append(m)
                rebuild(branches[best_i], bmembers[best_i])
            else:
                bid = f"b{len(branches)}_{m['h']}"
                br = Branch(bid, m["text"], m["vec"], 1.0, 0.0, [m["h"]], m["ts"], m["ts"])
                branches.append(br); bmembers.append([m])

        # merge near-duplicate branches (repeat until stable)
        merges = 0
        merged = True
        while merged and len(branches) > 1:
            merged = False
            for i in range(len(branches)):
                for j in range(i + 1, len(branches)):
                    if similarity(branches[i].vec, branches[j].vec) >= self.merge_tau:
                        bmembers[i] += bmembers[j]
                        rebuild(branches[i], bmembers[i])
                        del branches[j]; del bmembers[j]
                        merged = True
                        merges += 1
                        break
                if merged:
                    break

        # decay: stale, weakly-supported branches fade out
        kept = []
        for b in branches:
            age = max(0.0, now - b.last_reinforced)
            b.evidence = round(b.evidence * (0.5 ** (age / self.half_life)), 3)
            if b.evidence >= self.min_evidence * 0.5:
                kept.append(b)
        kept.sort(key=lambda b: (-b.evidence, b.branch_id))
        return kept, merges

    # ---- materialize + report ----
    def grow(self, scope: str = "default", now: Optional[float] = None) -> GrowReport:
        now = time.time() if now is None else now
        prev = {r[0] for r in self.db.execute(
            "SELECT branch_id FROM irminsul_branches WHERE scope=?", (str(scope),)).fetchall()}
        branches, merges = self._replay(scope, now)
        with self._lock:
            self.db.execute("DELETE FROM irminsul_branches WHERE scope=?", (str(scope),))
            for b in branches:
                self.db.execute(
                    "INSERT INTO irminsul_branches(branch_id, scope, label, concept_vec, evidence, "
                    "volatility, member_hashes, ts, last_reinforced, version) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (b.branch_id, str(scope), b.label, pack(b.vec), b.evidence, b.volatility,
                     json.dumps(b.member_hashes), b.ts, b.last_reinforced, VERSION))
            now_ids = {b.branch_id for b in branches}
            stats = {"branches": len(branches), "added": len(now_ids - prev),
                     "merged": merges, "decayed": len(prev - now_ids)}
            self.db.execute("INSERT INTO irminsul_snapshots(ts, scope, stats, version) VALUES(?,?,?,?)",
                            (now, str(scope), json.dumps(stats), VERSION))
            self.db.commit()
        return GrowReport(scope, len(branches), stats["added"], merges, stats["decayed"],
                          [b.summary() for b in branches[:5]])

    # ---- query ----
    def branches(self, scope: str = "default") -> List[Branch]:
        rows = self.db.execute(
            "SELECT branch_id, label, concept_vec, evidence, volatility, member_hashes, ts, last_reinforced "
            "FROM irminsul_branches WHERE scope=? ORDER BY evidence DESC", (str(scope),)).fetchall()
        return [Branch(r[0], r[1], unpack(r[2]), r[3], r[4], json.loads(r[5]), r[6], r[7]) for r in rows]

    def query(self, text: str, scope: str = "default", k: int = 5):
        q = encode_norm(text)
        scored = [(similarity(q, b.vec), b) for b in self.branches(scope)]
        scored.sort(key=lambda x: -x[0])
        return [(s, b) for s, b in scored[:k]]

    def status(self, scope: Optional[str] = None) -> dict:
        where, args = ("", ()) if scope is None else (" WHERE scope=?", (str(scope),))
        ev = self.db.execute("SELECT COUNT(*) FROM irminsul_events" + where, args).fetchone()[0]
        br = self.db.execute("SELECT COUNT(*) FROM irminsul_branches" + where, args).fetchone()[0]
        sn = self.db.execute("SELECT COUNT(*) FROM irminsul_snapshots" + where, args).fetchone()[0]
        return {"events": ev, "branches": br, "snapshots": sn}

    def export(self, scope: str = "default") -> List[dict]:
        return [b.summary() for b in self.branches(scope)]

    def reset(self, scope: str = "default"):
        with self._lock:
            for t in ("irminsul_events", "irminsul_branches", "irminsul_snapshots"):
                self.db.execute(f"DELETE FROM {t} WHERE scope=?", (str(scope),))
            self.db.commit()

    def close(self):
        self.db.close()
