# SPDX-License-Identifier: AGPL-3.0-or-later
"""Entity resolution — the seam that lets Irminsul anchor facts to stable, language-invariant
identities (e.g. user IDs) instead of raw surface strings. In NitoBot this is the Nexus identity
graph; here it's a pluggable interface so Irminsul connects to *any* bot. The default resolver
normalizes case/whitespace and applies an optional alias map."""
from __future__ import annotations

from typing import Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class EntityResolver(Protocol):
    """Map a surface mention ("Alice", "@alice", "alice#1234") to a stable canonical id."""

    def resolve(self, mention: str) -> str:
        ...


class DefaultEntityResolver:
    """Case/whitespace-normalizing resolver with an optional alias table. Deterministic and
    language-agnostic for ids; for free-text names it just normalizes."""

    def __init__(self, aliases: Optional[Dict[str, str]] = None):
        # alias keys are matched after normalization
        self._aliases = {self._norm(k): v for k, v in (aliases or {}).items()}

    @staticmethod
    def _norm(mention: str) -> str:
        return " ".join((mention or "").strip().lower().lstrip("@").split())

    def resolve(self, mention: str) -> str:
        n = self._norm(mention)
        return self._aliases.get(n, n)
