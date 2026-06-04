# HDC encoding spec (v1)

Irminsul's hypervectors follow **HOLO_SPEC v1**. Any implementation that follows this spec
produces **byte-identical** vectors, so knowledge is interoperable across runtimes and languages.
Pure bitwise Hyperdimensional Computing (HDC/VSA) — no model, no training, no floats in the core.

## Parameters
- `DIM = 8192` (bits per hypervector), `NGRAM = 3`, `SEED = "nito-hdc-v1"`.

## Symbol vector — one per byte value `b` (0..255)
1. `material = SHA256(SEED_utf8 ‖ b ‖ u32be(0)) ‖ SHA256(SEED_utf8 ‖ b ‖ u32be(1)) ‖ …`
   until `len ≥ DIM/8 = 1024` bytes; take the first 1024. Every block appends the big-endian
   u32 counter, starting at `ctr = 0`.
2. Unpack to `DIM` bits, **MSB-first within each byte**: bit `8*i + k` = bit `(7-k)` of byte `i`.

## Encoding a text → hypervector
1. `data = UTF-8 bytes of text` (use `0x00` if empty).
2. Trigrams: `grams = [data[i:i+3] for i in 0 .. max(1, len-2))]`.
3. For each gram, bind symbols with position by **circular left-shift** by `pos = 0,1,2`, then XOR:
   `gram_vec = roll(sym[g0],0) ^ roll(sym[g1],1) ^ roll(sym[g2],2)`.
4. **Bundle** by majority: dimension `d` is `1` iff `2 * count[d] > len(grams)` (ties → 0).
5. Pack `DIM` bits MSB-first into `DIM/8` bytes.

## Operations
- `bind(a, b) = a XOR b` (self-inverse).
- `bundle(V) =` majority vote (as above).
- `hamming(a, b) = popcount(a XOR b)`; `similarity = 1 - hamming/DIM` (~0.5 = unrelated).

## Matching normalization (layer convention, not part of the byte-spec)
For recall/clustering, text is normalized with `casefold()` + whitespace collapse **before**
`encode_bits`, so surface variants share trigrams. The spec-pure `encode_bits` is unchanged and is
what the conformance fixture pins.

## Conformance
`tests/hdc_fixture.json` maps text → hex vector, generated from the reference and **verified
byte-identical to Aris's holographic memory** (NitoBot `memory.encode`). `tests/test_hdc.py`
asserts it on every run.

## Cost (honest)
Encoding is `O(len(text) · DIM)` — ≈ a few ms per short message at DIM=8192. Not sub-µs; the
point is portability, determinism and condensation, not raw speed.
