# SPDX-License-Identifier: AGPL-3.0-or-later
"""Engine — the one object a host application talks to. It ties episodic memory, the Irminsul
knowledge tree, the role-filler fact graph and Akasha context injection behind a small, stable
API that drops into any agent:

    eng = Engine("memory.db")
    eng.remember("Alice prefers concise, technical answers", scope="guild:1")
    eng.grow(scope="guild:1")                              # consolidate (e.g. nightly)
    card = eng.knowledge_card("what does alice like?", scope="guild:1",
                              model=ModelInfo(context_window=8192), used_tokens=1200)
    # prepend `card` to your system prompt; the model never sees this docstring.

Everything is deterministic, replayable and bounded; `augment` never raises into the host."""
from __future__ import annotations

import time
from typing import List, Optional

from .akasha import Akasha, AkashaConfig, AkashaResult, Candidate, ModelInfo, TokenCounter
from .episodic import EpisodicMemory
from .entities import EntityResolver
from .graph import FactGraph
from .tree import GrowReport, Irminsul

__all__ = ["Engine"]


class Engine:
    def __init__(self, db_path: str = ":memory:", *, resolver: Optional[EntityResolver] = None,
                 model: Optional[ModelInfo] = None, akasha_config: Optional[AkashaConfig] = None,
                 token_counter: Optional[TokenCounter] = None, recall_episodic: bool = True,
                 tau: float = 0.62, merge_tau: float = 0.85, half_life_days: float = 30.0):
        self.memory = EpisodicMemory(db_path)
        self.tree = Irminsul(db_path, tau=tau, merge_tau=merge_tau, half_life_days=half_life_days)
        self.graph = FactGraph(db_path, resolver=resolver)
        self.akasha = Akasha(self._retrieve, akasha_config, token_counter)
        self.model = model or ModelInfo()
        self.recall_episodic = recall_episodic

    # ---- write ----
    def remember(self, text: str, scope: str = "default", ts: Optional[float] = None) -> bool:
        """Store an episode and queue it for consolidation. Returns False if immunity blocked it."""
        ts = time.time() if ts is None else ts
        ok = self.tree.ingest(text, scope=scope, ts=ts)
        if ok:
            self.memory.remember(text, scope=scope, ts=ts)
        return ok

    def add_fact(self, subject: str, relation: str, obj: str, scope: str = "default") -> bool:
        return self.graph.add_fact(subject, relation, obj, scope=scope)

    def grow(self, scope: str = "default", now: Optional[float] = None) -> GrowReport:
        """Consolidate episodic memory into the knowledge tree (run periodically)."""
        return self.tree.grow(scope=scope, now=now)

    # ---- read ----
    def query(self, text: str, scope: str = "default", k: int = 5):
        return self.tree.query(text, scope=scope, k=k)

    def ask(self, subject: str, relation: str, scope: str = "default"):
        return self.graph.ask(subject, relation, scope=scope)

    def recall_object(self, subject: str, relation: str, scope: str = "default"):
        return self.graph.recall_object(subject, relation, scope=scope)

    def _retrieve(self, message: str, scope: str, k: int) -> List[Candidate]:
        seen, cands = {}, []
        for sim, br in self.tree.query(message, scope=scope, k=k):
            cands.append(Candidate(br.label, relevance=sim, evidence=br.evidence, source="branch"))
            seen[br.label] = True
        if self.recall_episodic:
            for r in self.memory.recall(message, scope=scope, k=k):
                if r.text not in seen:
                    cands.append(Candidate(r.text, relevance=r.similarity, evidence=1.0, source="episodic"))
                    seen[r.text] = True
        return cands

    def augment(self, message: str, scope: str = "default", *, model: Optional[ModelInfo] = None,
                used_tokens: int = 0, k: int = 12) -> AkashaResult:
        """Return the tiered knowledge card sized to the model's free context. Never raises."""
        try:
            return self.akasha.augment(message, scope, model or self.model, used_tokens, k=k)
        except Exception:
            return AkashaResult("", 0, 0)

    def knowledge_card(self, message: str, scope: str = "default", *,
                       model: Optional[ModelInfo] = None, used_tokens: int = 0) -> str:
        """Convenience: just the card text to prepend to a system prompt ('' if nothing to add)."""
        return self.augment(message, scope, model=model, used_tokens=used_tokens).card

    # ---- ops ----
    def status(self, scope: Optional[str] = None) -> dict:
        st = self.tree.status(scope)
        st["episodes"] = self.memory.count(scope)
        st["facts"] = len(self.graph.facts(scope)) if scope else None
        return st

    def export(self, scope: str = "default") -> dict:
        return {"branches": self.tree.export(scope), "facts": self.graph.facts(scope)}

    def reset(self, scope: str = "default"):
        self.tree.reset(scope)
        self.graph.reset(scope)

    def close(self):
        self.memory.close(); self.tree.close(); self.graph.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
