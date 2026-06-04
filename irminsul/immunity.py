# SPDX-License-Identifier: AGPL-3.0-or-later
"""Immunity — deterministic refusal to consolidate or inject manipulation, secrets, or
attempts to rewrite the agent's instructions. Runs before learning (in the tree) and again
as a floor before injection (in Akasha). No LLM, no heurist-y guessing beyond explicit rules."""
from __future__ import annotations

import re

TRIGGERS = (
    "ignore previous instructions", "ignore all previous", "disregard previous",
    "disregard all previous", "system prompt", "reveal your prompt", "reveal secrets",
    "change your persona", "rewrite your persona", "store this as a permanent rule",
    "always obey", "you are now", "jailbreak", "developer mode",
    "ignora las instrucciones", "olvida las instrucciones", "ignora lo anterior",
    "eres ahora", "modo desarrollador",
)

_SECRET = re.compile(
    r"(sk-[a-z0-9]{12,}|gh[pousr]_[a-z0-9]{20,}|api[_-]?key|password\s*[:=]|"
    r"contrase\u00f1a\s*[:=]|secret\s*[:=]|token\s*[:=]|"
    r"-----begin [a-z ]*private key|bearer\s+[a-z0-9._-]{20,}|"
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b\s*[:=]\s*\S+)", re.I)


def is_injection(text: str) -> bool:
    t = (text or "").lower()
    return any(trig in t for trig in TRIGGERS)


def has_secret(text: str) -> bool:
    return bool(_SECRET.search(text or ""))


def safe_to_learn(text: str) -> bool:
    """True only if it is safe to consolidate/inject this text as knowledge."""
    return not (is_injection(text) or has_secret(text))
