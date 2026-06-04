# SPDX-License-Identifier: AGPL-3.0-or-later
"""Irminsul — holographic knowledge consolidation + budget-aware context augmentation for any
LLM agent. Deterministic, model-free, replayable. Built on the HOLO_SPEC v1 HDC substrate.

    🌳 Irminsul stores and condenses what is known.
    📡 Akasha decides what to whisper into the context, and how.
"""
from . import hdc, immunity
from .akasha import Akasha, AkashaConfig, AkashaResult, Candidate, ModelInfo, \
    HeuristicTokenCounter, TokenCounter, tiktoken_counter
from .engine import Engine
from .entities import DefaultEntityResolver, EntityResolver
from .episodic import EpisodicMemory, Recall
from .graph import FactGraph, fact_vector, unbind_object
from .tree import Branch, GrowReport, Irminsul

__version__ = "0.1.0"

__all__ = [
    "Engine", "Irminsul", "EpisodicMemory", "FactGraph", "Akasha", "AkashaConfig",
    "AkashaResult", "Candidate", "ModelInfo", "TokenCounter", "HeuristicTokenCounter",
    "tiktoken_counter", "EntityResolver", "DefaultEntityResolver", "Branch", "GrowReport",
    "Recall", "fact_vector", "unbind_object", "hdc", "immunity", "__version__",
]
