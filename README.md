# 🌳 Irminsul

**Holographic knowledge consolidation + budget-aware context augmentation for any LLM agent.**
Deterministic, model-free, replayable. No embeddings API, no GPU, no training.

> 🌳 **Irminsul** stores and *condenses* what is known — turning raw episodic memory into a
> compact, bounded tree of holographic concepts.
> 📡 **Akasha** decides what to *whisper* into the model's context, and how — sizing a tiered
> knowledge card to the active model's free context window.

Irminsul is a standalone library (extracted from the NitoBot memory work) that plugs into **any**
bot or agent: you give it text, it consolidates knowledge, and on each turn it hands you a
context-sized "knowledge card" to prepend to your prompt. It is built on the same HDC/VSA
substrate as Aris's holographic memory (`HOLO_SPEC v1`), so vectors are **byte-identical** and
interoperable.

---

## Why

Flat episodic memory (one vector per message, recall by similarity) doesn't scale as *knowledge*:
it grows without bound, never generalizes (50 messages saying the same thing are 50 vectors, not
one fact), and has no stable semantic layer. Irminsul adds the missing consolidation step — the
equivalent of turning episodic memory into semantic memory — deterministically and for free.

| Layer | Answers |
|---|---|
| Episodic memory | *what happened* |
| 🌳 **Irminsul** | *what is known* (condensed) |
| 📡 **Akasha** | *what to surface now, and how* |

## Install

```bash
pip install irminsul            # core (numpy only)
pip install "irminsul[tiktoken]"  # + accurate token counting (optional)
```

## Quickstart — connect to any bot

```python
from irminsul import Engine, ModelInfo

eng = Engine("knowledge.db")                      # sqlite-backed, or ":memory:"

# 1) feed it text as your bot sees messages (immunity blocks secrets/injection)
eng.remember("Alice prefers concise, technical, honest answers", scope="guild:1")
eng.remember("the tournament is on Saturday at 8pm", scope="guild:1")

# 2) consolidate periodically (e.g. nightly) — episodic -> bounded knowledge tree
print(eng.grow(scope="guild:1"))

# 3) on each turn, get a context-sized knowledge card and prepend it to your prompt
card = eng.knowledge_card(
    "what does alice like?", scope="guild:1",
    model=ModelInfo(name="gpt-4o", context_window=128000),
    used_tokens=1200,                              # system + history + tools already in the prompt
)
messages = [{"role": "system", "content": system_prompt + "\n\n" + card}, ...]
```

`augment(...)` returns an `AkashaResult` (card, budget, foreground/ambient items, suppressed count)
if you want the details. **It never raises into your bot** — on any internal error it returns an
empty card and your agent answers normally.

### Structured facts (exact + analogical)

```python
eng.add_fact("Alice", "favorite color", "blue", scope="guild:1")
eng.ask("alice", "favorite color", "guild:1")     # -> [("blue", 1.0)]   exact
eng.recall_object("alice", "favorite color", "guild:1")  # -> "blue"      VSA unbinding
```

Anchor entities to stable ids (so facts survive aliases/languages) with a custom
`EntityResolver` — the seam that replaces a bot's identity graph.

## CLI

```bash
irminsul remember "Alice likes short answers" --db know.db --scope guild:1
irminsul grow                       --db know.db --scope guild:1
irminsul query "what does alice like" --db know.db --scope guild:1
irminsul preview --msg "who is alice?" --db know.db --scope guild:1 --ctx 16000 --used 800
irminsul status | export | reset    --db know.db --scope guild:1
```

## How it works

- **HDC substrate** (`hdc.py`) — 8192-bit hypervectors, byte-trigram encoding, XOR binding,
  majority-vote bundling, Hamming similarity. Byte-identical to `HOLO_SPEC v1` (see [SPEC.md](SPEC.md)).
- **Irminsul tree** (`tree.py`) — incremental *leader clustering* (one pass, not O(N²)); each
  branch is the majority-bundle of its members (N episodes → ~1 KB prototype); decay/merge/reinforce
  keep the tree **bounded**. The event ledger is the source of truth: `current_tree = replay(events)`.
- **Fact graph** (`graph.py`) — role-filler binding so facts are reversible by *unbinding*.
- **Akasha** (`akasha.py`) — sizes a knowledge budget as an **adaptive %** of the model's free
  context (more on factual turns, less on casual chat), selects **foreground / ambient / suppressed**
  tiers, packs greedily within budget, and renders a card that instructs the model *how* to use it.
- **Immunity** (`immunity.py`) — secrets and prompt-injection are never consolidated or injected.

See the module docstrings and [SPEC.md](SPEC.md) for details, and the flow below.

```
text → episodic memory → Irminsul (cluster → branches → decay/merge) → Akasha (budget → tiers → card) → your prompt
```

## Honest scope

- **Model-free, deterministic consolidation** — not semantic understanding. It condenses by
  statistical/holographic similarity.
- **Byte-trigram similarity favors surface/keyword/entity overlap.** Near-duplicate and
  shared-term recall is strong; cross-lingual or pure-paraphrase semantic recall is weak by
  design. For precise structured recall use the **fact graph**; for semantic recall, plug in an
  external embedder behind the same `Engine` API. Tier thresholds sit just above the ~0.50 HDC
  noise floor accordingly.
- **Cost is ms, not sub-µs** at DIM=8192 (same as the HDC memory). The win is portability,
  condensation, determinism and replayability — not raw speed.
- Server/global knowledge layers and HDC-clustering-driven promotion beyond leader-clustering are
  future work.

## Tests

```bash
pip install -e ".[dev]" && pytest      # 19 tests: hdc/conformance, episodic, tree, graph, akasha, engine
```

## License

Dual-licensed: **AGPL-3.0-or-later** (see [`LICENSE`](LICENSE)) **or a commercial license** for
proprietary/closed use. See [`LICENSING.md`](LICENSING.md).
