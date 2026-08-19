# Results of the executable toy experiment

Run configuration:

```text
PyTorch: 2.8.0
device: CPU
seed: 42
training steps: 200
batch size: 64
d_model: 64
Transformer layers: 2
attention heads: 4
within-token byte budget P: 16
Fourier frequency pairs K: 64
families: 16, including angel/glean and listen/silent
training examples: 144
held-out typo examples: 192
vocabulary: 116 whole-token surfaces
```

All variants reached 100% training accuracy. The relevant measurement is
accuracy on whole-word token surfaces that were present in the vocabulary but
never appeared in training.

| Input embedding | Fixed-code dimension | Learned input parameters | Held-out accuracy | Substitution | Transposition | Insertion | Deletion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense row table | 116 IDs | 7,424 | 4.17% | 0.00% | 6.25% | 10.42% | 0.00% |
| Kronecker, P=16 | 4,096 | 262,144 | 95.31% | 100% | 100% | 100% | 81.25% |
| Fourier full | 128 | 8,192 | 91.15% | 100% | 93.75% | 81.25% | 89.58% |
| Fourier low | 128 | 8,192 | 100% | 100% | 100% | 100% | 100% |
| Fourier mixed | 128 | 8,192 | 100% | 100% | 100% | 100% | 100% |
| Fourier v2 fixed | 197 | 12,608 | 95.31% | 100% | 100% | 87.50% | 93.75% |
| Fourier v2 learned spectrum | 197 | 12,672 | 97.40% | 100% | 100% | 100% | 89.58% |
| Fourier v2 learned + MLP + contrastive | 197 | 46,081 | 97.40% | 100% | 100% | 89.58% | 100% |

The v2 rows are from `results/toy_results_v2.json`. They follow the intended
order: fixed safe codec, learned regularized spectrum, and only then the
nonlinear/contrastive ablation. The final two tie overall but fail on different
typo categories, so this toy run does not establish that the MLP helps.

## Complete-vocabulary collision audit

`audit_embeddings.py` checked all 116 toy-vocabulary surfaces plus two distinct
36-byte Devanagari probes that share their first 32 bytes.

| Fixed codec | Dimension | float32 collisions | float16 collisions | bfloat16 collisions | float32 rank |
|---|---:|---:|---:|---:|---:|
| Kronecker, P=32 | 8,192 | 1 | 1 | 1 | 83 |
| Original Fourier mixed, P=32 | 128 | 1 | 1 | 1 | 83 |
| Collision-safe Fourier v2 | 197 | 0 | 0 | 0 | 118 |

The one old-codec collision is the deliberately constructed Devanagari prefix
pair. These counts prove separation only for this finite audited vocabulary,
not for every possible Unicode string. Machine-readable details are in
`results/collision_audit.json`.

## What this run demonstrates

The dense model memorized every trained word-family token, but an unseen token
uses an untrained independent row. Its 4.17% held-out accuracy is below the
6.25% random baseline for 16 balanced classes; variation around chance is
expected with only 192 examples.

Kronecker generalized because held-out spellings share byte-position features
with trained words. Deletions were its weakest category because every byte
after the deletion changes its absolute coordinate.

The full-spectrum Fourier position kernel is approximately zero at every
nonzero integer offset. It consequently behaves much like strict positional
matching and was weaker on insertions than the smooth spectra.

The low and mixed spectra achieved perfect accuracy here. That result should
not be interpreted as “low frequencies are best.” The task is small enough for
both models to separate the included anagrams despite their high raw-code
similarity. A larger vocabulary with many hard near-anagrams could expose
order-confusion failures that this test does not.

## The designed geometry is visible before training

Selected fixed-code cosine similarities:

| Pair | Kronecker | Fourier full | Fourier low | Fourier mixed |
|---|---:|---:|---:|---:|
| `cat` / `act` | 0.333 | 0.493 | 0.954 | 0.739 |
| `network` / `netxwork` | 0.400 | 0.362 | 0.887 | 0.572 |
| `angel` / `glean` | -0.001 | 0.151 | 0.585 | 0.460 |

The same-position positional-kernel value is 1 for every spectrum. At a
one-position displacement it is approximately:

```text
full:   0.000
low:    0.896
mixed:  0.448
```

This is the intended control knob. Low frequencies make insertion-shifted
characters close, but also make reordered valid words close. Mixed frequencies
occupy the middle ground.

## What this run does not prove

This is a synthetic next-label task, not autoregressive language modelling over
natural text. It does not establish better validation perplexity, semantic
quality, multilingual behavior, scaling, runtime, or training stability. It
only verifies that the implementation has the proposed geometric mechanism and
that a tiny Transformer can learn through it.

The machine-readable output, including learning curves, is in
`results/toy_results.json`.

## Larger geometry and robustness checks

The streaming stress benchmark used 5,000 frequency-ranked English words. It
scanned all 12,497,500 distinct word pairs per encoder without materializing a
full Gram matrix. For the collision-safe combined code it measured:

| Measurement | Result |
|---|---:|
| Exact collisions | 0 |
| Maximum distinct-pair cosine | 0.93945 |
| 99th-percentile distinct-pair cosine | 0.565 |
| Substitution pairs discovered | 3,295 |
| Insertion/deletion pairs discovered | 1,856 |
| Fingerprint seed attempts | 1 |

These values scope the claim to this audited vocabulary. A changed vocabulary
or storage precision must be audited again.

The 2,000-word rank sweep shows diminishing but continuing returns as the
number of frequency pairs `K` increases:

| K | Local-lane effective rank | Combined-code effective rank |
|---:|---:|---:|
| 8 | 7.78 | 9.11 |
| 16 | 14.84 | 17.04 |
| 32 | 22.13 | 24.98 |
| 64 | 34.60 | 38.50 |
| 128 | 44.72 | 49.31 |
| 256 | 51.49 | 56.49 |

The deterministic 200-step integration guard retained 95.31% held-out typo
accuracy for the fixed safe codec and passed all three broad regression
thresholds. Machine-readable reports are in `results/stress_benchmark.json`,
`results/rank_sweep.json`, and `results/regression_benchmark.json`.
