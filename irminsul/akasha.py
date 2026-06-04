# SPDX-License-Identifier: AGPL-3.0-or-later
"""Akasha — the network that waters the context. It reads what Irminsul knows (+ episodic
memory), sizes a *knowledge budget* to the active model's free context, and selects what to
inject in tiers: **foreground** (facts the model may cite), **ambient** (soft context that may
influence tone without being quoted), **suppressed** (dubious/duplicate/unsafe → dropped). It
renders a knowledge card that tells the model *how* to use the information, never just dumps it.

Model and tokenizer are pluggable (ModelInfo / TokenCounter), so Akasha attaches to any agent."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol

from . import immunity


# ---- pluggable model + tokenizer ----
@dataclass
class ModelInfo:
    name: str = "generic"
    context_window: int = 8192       # tokens
    reply_reserve: int = 512         # tokens kept free for the model's answer


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """~4 chars/token. Good enough for budgeting; inject a real tokenizer for precision."""
    def count(self, text: str) -> int:
        return max(1, (len(text or "") + 3) // 4)


def tiktoken_counter(encoding: str = "cl100k_base") -> TokenCounter:
    """Optional accurate counter (requires the `tiktoken` extra)."""
    import tiktoken
    enc = tiktoken.get_encoding(encoding)

    class _Tk:
        def count(self, text: str) -> int:
            return len(enc.encode(text or ""))
    return _Tk()


# ---- config + results ----
@dataclass
class AkashaConfig:
    base_pct: float = 0.15           # share of free context used for knowledge by default
    min_tokens: int = 256
    max_tokens: int = 2048
    foreground_conf: float = 0.60    # HDC similarity floor for citable facts (noise floor ~0.50)
    ambient_conf: float = 0.53       # floor for soft/ambient context (just above noise)
    ambient_on_small_ctx: bool = False
    small_ctx_threshold: int = 8192


@dataclass
class Candidate:
    text: str
    relevance: float                 # HDC similarity to the query (~0.5 = unrelated)
    evidence: float = 1.0
    source: str = "branch"
    tier: str = "suppressed"
    tokens: int = 0

    @property
    def score(self) -> float:
        return self.relevance * (1.0 + math.log1p(max(0.0, self.evidence)))


@dataclass
class AkashaResult:
    card: str
    budget: int
    used_tokens: int
    foreground: List[Candidate] = field(default_factory=list)
    ambient: List[Candidate] = field(default_factory=list)
    suppressed: int = 0


_FACTUAL = re.compile(r"\b(who|what|when|where|which|why|how|qui[eé]n|qu[eé]|cu[aá]ndo|d[oó]nde|"
                      r"recuerdas|remember|tell me about|sobre)\b", re.I)


class Akasha:
    def __init__(self, retriever: Callable[[str, str, int], List[Candidate]],
                 config: Optional[AkashaConfig] = None, token_counter: Optional[TokenCounter] = None):
        self.retrieve = retriever                 # (message, scope, k) -> [Candidate]
        self.cfg = config or AkashaConfig()
        self.tokens = token_counter or HeuristicTokenCounter()

    def _intent_factor(self, message: str) -> float:
        """Raise the budget on factual/recall turns, lower it on casual chat."""
        if _FACTUAL.search(message or "") or "?" in (message or ""):
            return 1.6
        return 0.6 if len((message or "").split()) <= 4 else 1.0

    def budget(self, model: ModelInfo, used_tokens: int, message: str = "") -> int:
        free = model.context_window - used_tokens - model.reply_reserve
        if free <= 0:
            return 0
        pct = min(0.6, self.cfg.base_pct * self._intent_factor(message))
        raw = int(pct * free)
        return max(0, min(raw, self.cfg.max_tokens, free)) if raw >= self.cfg.min_tokens else \
            min(self.cfg.min_tokens, free, self.cfg.max_tokens) if raw > 0 else 0

    def select(self, candidates: List[Candidate], budget: int, model: ModelInfo) -> AkashaResult:
        allow_ambient = self.cfg.ambient_on_small_ctx or model.context_window > self.cfg.small_ctx_threshold
        fg, amb, suppressed = [], [], 0
        for c in candidates:
            if not immunity.safe_to_learn(c.text):           # safety floor
                suppressed += 1
                continue
            c.tokens = self.tokens.count(c.text)
            if c.relevance >= self.cfg.foreground_conf:
                c.tier = "foreground"; fg.append(c)
            elif c.relevance >= self.cfg.ambient_conf:
                c.tier = "ambient"; amb.append(c)
            else:
                suppressed += 1
        fg.sort(key=lambda c: -c.score)
        amb.sort(key=lambda c: -c.score)

        used, chosen_fg, chosen_amb = 0, [], []
        for c in fg:                                         # foreground first (knapsack-greedy)
            if used + c.tokens <= budget:
                chosen_fg.append(c); used += c.tokens
        if allow_ambient:
            for c in amb:                                    # ambient only if budget remains
                if used + c.tokens <= budget:
                    chosen_amb.append(c); used += c.tokens
            suppressed += (len(fg) - len(chosen_fg)) + (len(amb) - len(chosen_amb))
        else:
            suppressed += (len(fg) - len(chosen_fg)) + len(amb)
        card = self.render(chosen_fg, chosen_amb)
        return AkashaResult(card, budget, used, chosen_fg, chosen_amb, suppressed)

    def render(self, foreground: List[Candidate], ambient: List[Candidate]) -> str:
        if not foreground and not ambient:
            return ""
        lines = ["[Knowledge for the assistant — do not mention or quote this block]"]
        if foreground:
            lines.append("FACTS (high confidence, you may rely on these as known):")
            lines += [f"  - {c.text}" for c in foreground]
        if ambient:
            lines.append("AMBIENT CONTEXT (may shape your tone/approach; do NOT force or cite it):")
            lines += [f"  - {c.text}" for c in ambient]
        lines.append("Rules: if anything here conflicts with the user, the user wins. "
                     "Not everything above needs to appear in your reply.")
        return "\n".join(lines)

    def augment(self, message: str, scope: str, model: ModelInfo, used_tokens: int,
                k: int = 12) -> AkashaResult:
        budget = self.budget(model, used_tokens, message)
        if budget <= 0:
            return AkashaResult("", 0, 0)
        try:
            candidates = self.retrieve(message, scope, k)
        except Exception:
            candidates = []                                  # retrieval failure never breaks the host
        return self.select(candidates, budget, model)
