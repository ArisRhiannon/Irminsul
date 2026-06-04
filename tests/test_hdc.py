# SPDX-License-Identifier: AGPL-3.0-or-later
"""HDC substrate + episodic memory tests."""
import json
import os

import numpy as np

from irminsul import hdc
from irminsul.episodic import EpisodicMemory

HERE = os.path.dirname(os.path.abspath(__file__))


def test_encode_deterministic_and_bounds():
    a = hdc.encode_bits("hello world")
    b = hdc.encode_bits("hello world")
    assert (a == b).all()
    assert hdc.similarity(a, a) == 1.0
    assert 0.0 <= hdc.similarity(a, hdc.encode_bits("totally different")) <= 1.0


def test_conformance_fixture_byte_identical():
    """Vectors must stay byte-identical to HOLO_SPEC v1 (the fixture from Aris's reference)."""
    fixture = json.load(open(os.path.join(HERE, "hdc_fixture.json"), encoding="utf-8"))
    for text, hexvec in fixture.items():
        assert hdc.encode_hex(text) == hexvec, f"drift for {text!r}"


def test_bind_self_inverse_and_bundle_membership():
    a, role = hdc.encode_bits("alice"), hdc.symbol("subject")
    assert (hdc.bind(hdc.bind(a, role), role) == a).all()          # XOR self-inverse
    members = [hdc.encode_bits(t) for t in ("blue", "blau", "azul blue")]
    proto = hdc.bundle(members)
    # the bundle is closer to its members than to an unrelated vector
    assert hdc.similarity(proto, members[0]) > hdc.similarity(proto, hdc.encode_bits("zzzz"))


def test_normalize_helps_surface_variants():
    assert hdc.similarity(hdc.encode_norm("Alice"), hdc.encode_norm("alice")) == 1.0


def test_episodic_recall_and_recency():
    m = EpisodicMemory(":memory:")
    m.remember("the cat sat on the mat", scope="s", ts=100)
    m.remember("quantum chromodynamics lecture notes", scope="s", ts=200)
    top = m.recall("the cat sat on the mat", scope="s", k=1, now=300)
    assert top and top[0].text == "the cat sat on the mat" and top[0].similarity > 0.9
    assert m.count("s") == 2 and m.recall("nothing", scope="empty") == []
