# Kronecker vs. Real Fourier Embeddings — from zero to a trained Transformer

This project is a beginner-friendly, executable explanation of four ways to
turn a token ID into a vector:

1. a normal dense embedding table;
2. the paper's byte-position Kronecker codec;
3. the original **Mixed-Spectrum Real Fourier Binding Embedding (MS-RFBE)**;
4. a collision-safe v2 that implements the proposed improvements in order.

It includes mathematical arguments, unit tests that demonstrate the arguments,
and one small causal Transformer trained with each embedding. The training task
is intentionally synthetic and small. It demonstrates structural
generalization; it is **not** evidence that Fourier embeddings improve a
large-scale language model.

## 1. The complete pipeline

A tokenizer normally performs:

```text
text -> token IDs -> learned embedding rows -> Transformer -> prediction
```

Kronecker and Fourier change only the middle step:

```text
token ID -> token surface bytes -> fixed structural code
         -> one learned shared projection -> Transformer
```

There are two different kinds of position:

- **byte position inside a token:** the `n` in `network` is at byte position 0;
- **token position inside a prompt:** `network` may be token 3 in a sentence.

Kronecker/Fourier handle the first. The Transformer's sequence-position
embedding handles the second.

## 2. Fourier transform in plain language

A sequence can be described either by its values at each position or by how
much it contains of waves at different frequencies.

```text
position description  <---- Fourier transform ---->  wave description
```

For a real sequence `x[p]`, a discrete Fourier coefficient is

```math
X_k = \sum_{p=0}^{P-1} x[p]
\left(\cos(2\pi kp/P)-i\sin(2\pi kp/P)\right).
```

The `i` is convenient notation, not a requirement. A complex number is stored
by two real values, so a frequency channel can be represented as

```math
[\cos(\theta),\ \sin(\theta)].
```

- amplitude says how much of a wave is present;
- frequency says how quickly it turns;
- phase says where it starts.

Keeping every Fourier coefficient is invertible: the inverse transform recovers
the original sequence. Fourier transformation changes coordinates; it does not
create information.

## 3. Why “one character wave, then add” fails

Give each character a vector `u(c)` and define

```math
z(w)=\sum_p u(w_p).
```

Addition is commutative, so

```math
z(\text{cat})=u(c)+u(a)+u(t)
             =u(a)+u(c)+u(t)=z(\text{act}).
```

This is an exact proof that unbound addition is a bag of characters. The test
`test_plain_addition_loses_order` verifies it numerically.

The missing operation is **binding**:

```math
\boxed{\text{token code}=\sum_p
\operatorname{Bind}(\text{byte at }p,\text{position }p)}.
```

Addition bundles several bound items into one vector. Binding preserves which
byte filled which role.

## 4. What Kronecker binding does

Let `e_b` be the 256-dimensional one-hot vector for byte `b`, and `e_p` the
`P`-dimensional one-hot vector for byte position `p`. Kronecker uses

```math
\kappa(w)=\frac{1}{\sqrt L}\sum_{p=0}^{L-1}e_{b_p}\otimes e_p.
```

The tensor product has one active coordinate for every `(byte, position)` pair.
With `P=32`, its dimension is

```math
D=256\times32=8192.
```

The final token embedding is

```math
E(w)=\operatorname{ZNorm}(\kappa(w))W_K,
\qquad W_K\in\mathbb R^{8192\times d_{model}}.
```

Only `W_K` is learned.

### Proposition 1: Kronecker is collision-free before truncation

Assume two nonempty byte strings `x` and `y` have lengths at most `P`. Every
active coordinate of `kappa(x)` tells us both a position `p` and the byte at
that position. If `kappa(x)=kappa(y)`, their active-coordinate sets are equal;
therefore their lengths and the byte at every position are equal. Hence

```math
\kappa(x)=\kappa(y)\Longrightarrow x=y.
```

Per-row z-normalization changes the two numerical levels (active and inactive)
but not which coordinates are active, so it retains this property for nonempty
strings.

### Truncation breaks the proposition

Let `T_P` be UTF-8-safe prefix truncation. The actual implementation encodes
`T_P(w)`, so

```math
T_P(x)=T_P(y)\Longrightarrow\kappa(x)=\kappa(y).
```

For three-byte Indic codepoints and `P=32`, safe truncation often backs down to
30 bytes. `test_utf8_safe_truncation_and_collision` constructs two different
Devanagari strings that consequently receive identical Kronecker codes.

## 5. Full Fourier Kronecker is only a basis change

Arrange the Kronecker code as a matrix

```math
X_{b,p}=1[b_p=b],\qquad X\in\mathbb R^{256\times P}.
```

Let `F_b` and `F_p` be complete orthogonal real Fourier bases. Then

```math
\widehat X=F_b^T X F_p.
```

Vectorization gives

```math
\operatorname{vec}(\widehat X)
=(F_p^T\otimes F_b^T)\operatorname{vec}(X).
```

The matrix multiplying `vec(X)` is orthogonal. Therefore a full Fourier
encoding has the same dimension, preserves inner products, and can be absorbed
into the learned projection. It is mathematically equivalent to Kronecker, not
a compressed alternative.

This exact equivalence assumes that the Fourier rotation is applied after the
Kronecker z-normalization, or that a rotation-invariant L2/RMS normalization is
used. Independently subtracting the coordinate mean after changing basis is not
rotation-invariant and would break exact equivalence.

## 6. The proposed solution: MS-RFBE

For frequency channel `k`, assign byte `b` a fixed deterministic phase
`theta[k,b]` and represent it by the real unit vector

```math
u_k(b)=
\begin{bmatrix}\cos\theta_{k,b}\\\sin\theta_{k,b}\end{bmatrix}.
```

Position rotates that vector:

```math
R_k(p)=
\begin{bmatrix}
\cos(\omega_kp)&-\sin(\omega_kp)\\
\sin(\omega_kp)& \cos(\omega_kp)
\end{bmatrix}.
```

The fixed token code is

```math
\Phi(w)=\frac{1}{\sqrt{K(L+1)}}
\sum_{p=0}^{L}
\operatorname{concat}_{k=1}^{K} R_k(p)u_k(b_p),
```

where the last symbol is an explicit end-of-token marker. The learned embedding
is

```math
E_F(w)=\operatorname{ZNorm}(\Phi(w))W_F,
\qquad W_F\in\mathbb R^{2K\times d_{model}}.
```

The code is entirely real. `K=64` gives only 128 fixed features instead of
Kronecker's 4096 features at `P=16` or 8192 at `P=32`.

### Proposition 2: position binding makes order visible

For one channel,

```math
R(p)u(a)+R(q)u(b)
```

generally differs from

```math
R(p)u(b)+R(q)u(a).
```

Equality would require a special cancellation among independently assigned
phases. With phases sampled from a continuous distribution, that event has
probability zero for a fixed unequal pair. In finite precision, we still test
for near-collisions rather than claiming perfect injectivity.

### Proposition 3: the frequency spectrum defines positional similarity

The dot product of two rotated unit phasors is

```math
\langle R_k(p)u_k(b),R_k(q)u_k(c)\rangle
=\cos(\theta_{k,b}-\theta_{k,c}+\omega_k(p-q)).
```

The byte phases are independent and uniform. Taking expectation over them gives

```math
\mathbb E[\langle\Phi(x),\Phi(y)\rangle]
\propto\sum_{p,q}1[x_p=y_q]k_{pos}(p-q),
```

where

```math
k_{pos}(\Delta)=\frac1K\sum_k\cos(\omega_k\Delta).
```

This proves that choosing frequencies chooses how much the same byte at nearby
positions should match.

- A complete uniform DFT grid satisfies

  ```math
  \frac1P\sum_{k=0}^{P-1}\cos(2\pi k\Delta/P)
  =1[\Delta=0\pmod P].
  ```

  It behaves like exact Kronecker position matching. The unit test
  `test_full_spectrum_is_delta_on_dft_grid` verifies this identity.

- Low frequencies rotate slowly, so `k_pos(1)` is large: neighboring positions
  remain similar.

- MS-RFBE uses half low frequencies and half full-band frequencies. The low
  half supplies insertion/deletion locality; the full-band half protects exact
  order.

### Proposition 4: an irrational frequency prevents an exact finite period

For an integer displacement `P`, the positional kernel satisfies

```math
k_{pos}(P)=1
\Longleftrightarrow
\cos(\omega_kP)=1\ \text{for every }k.
```

The reverse direction follows because every cosine is at most one: their mean
can equal one only if every term equals one. If every
`omega_k/(2 pi)` is rational, write those ratios with integer denominators.
Their least common multiple supplies a nonzero `P` for which all rotations
return to their starting phases. This is the exact periodic alias in a finite
DFT grid.

If at least one `omega_j/(2 pi)` is irrational, no nonzero integer `P` can make
`omega_j P` an integer multiple of `2 pi`. Therefore the real-valued frequency
system has no exact finite common period. The golden-ratio high-frequency bank
ensures this condition in the mathematical construction.

Stored float32 frequencies are rational approximations, so the implementation
also reports a bounded recurrence statistic

```math
1-\max_{1\le P\le P_{max}} k_{pos}(P).
```

The unit test checks that no offset through 4096 returns near one, while the
DFT control returns exactly to one at its grid period.

### Proposition 5: compression must introduce interference

Kronecker has `D=256P` mutually orthogonal byte-position basis vectors. Their
Gram matrix is the `D x D` identity and has rank `D`.

Any compressed representation in `m<D` real dimensions has a Gram matrix of
rank at most `m`. It therefore cannot reproduce the identity Gram matrix
exactly. Consequently MS-RFBE cannot simultaneously preserve every
byte-position inner product perfectly.

This is the honest trade-off:

```text
smaller projection + controllable locality
                    versus
exact orthogonality + guaranteed pre-truncation separation
```

Random phases make interference small on average, but they do not provide
Kronecker's absolute guarantee.

## 7. Collision-safe MS-RFBE v2

The original encoder remains in the project as an ablation. The new
`CollisionSafeFourierEmbedding` adds the improvements in this order:

1. **No silent truncation.** It binds every UTF-8 byte. The old `P` is now only
   a reference scale for frequency and length features.
2. **Aperiodic mixed frequencies.** Half the channels are smooth and half use
   an irrational-rotation full-band schedule. A `P`-position repeat is no
   longer an exact alias.
3. **A deterministic low-coherence byte codebook.** The 256 bytes plus EOS are
   rows from selected columns of a 257-point Fourier frame. At `K=64`, its
   measured maximum off-diagonal coherence is `0.06654`.
4. **EOS and explicit length.** EOS is rotated to position `L`, and five fixed
   real features encode byte length separately from bundled amplitude.
5. **A full-string fingerprint lane.** A keyed `B`-bit BLAKE2b fingerprint is
   concatenated at a small scale. Initialization searches deterministically
   for a seed with no collision on the supplied vocabulary.
6. **A complete-vocabulary audit.** `audit_embeddings.py` checks every code row
   at float32, float16 and bfloat16 and reports rank and near-collisions.
7. **A learned, regularized spectrum.** Optional bounded frequency deltas use a
   target-kernel loss, a frequency-diversity loss, and a drift penalty.
8. **Only then, nonlinear separation.** The last ablation enables a gated
   residual MLP and a training-only triplet margin loss.

The v2 fixed code is

```math
C(w)=\operatorname{Normalize}\left[
\Phi_{all\ bytes+EOS}(w),\;\alpha h_B(w),\;\beta\ell(w)
\right].
```

Here `h_B` is the fixed fingerprint and `ell` contains explicit length
features. With `K=64` and `B=64`, the code has `128+64+5=197` dimensions.

### Proposition 6: audited-vocabulary separation

Let `S` be the finite set of distinct surfaces supplied to the encoder, and
suppose seed selection has verified

```math
x\ne y\in S \Longrightarrow h_B(x)\ne h_B(y).
```

Every fingerprint vector has the same nonzero norm. If two final normalized
codes were equal, their unnormalized concatenated vectors would be positive
scalar multiples. Comparing their equal-norm fingerprint lanes forces that
scalar to be one and then forces the fingerprints to be equal, a contradiction.
Therefore

```math
x\ne y\in S \Longrightarrow C(x)\ne C(y).
```

This is a finite-vocabulary guarantee checked at actual storage precision, not
an injectivity proof for every possible string. Duplicate surface strings are
intentionally identical. A changed vocabulary must be re-audited, and the
fingerprint seed becomes part of the codec/checkpoint identity.

The fingerprint protects identity while the Fourier lane supplies locality.
This separates two roles that a very small compressed lane cannot perform
perfectly at once.

## 8. Parameter comparison

Ignoring the small fixed buffers:

```math
\begin{aligned}
N_{dense} &= Vd_{model},\\
N_{kron}  &= 256P\,d_{model},\\
N_{RFBE}  &= 2K\,d_{model},\\
N_{v2}    &= (2K+B+5)d_{model}+K_{learned}.
\end{aligned}
```

Here `K_learned` is zero for a fixed spectrum and `K` when its bounded
frequency offsets are trained.

For `V=131072`, `P=32`, `K=256`, and `d_model=8096`:

```text
dense:       1,061,158,912 input parameters
Kronecker:      66,322,432 input parameters
RFBE:            4,145,152 input parameters
```

This is only input-side accounting. The standard vocabulary output head still
depends on `V`.

The optional residual MLP adds parameters and is reported as a separate
capacity ablation. Fixed byte, fingerprint, and cached-code buffers are not
trainable, but they still consume storage in this pedagogical implementation.

## 9. What the tiny Transformer experiment tests

Each complete word is treated as one token. Sixteen roots such as `network`,
`compute`, and `tensor` define sixteen labels. Training sees each root and simple
suffix variants. Testing uses tokens never presented during training:

- one-byte substitutions;
- adjacent transpositions;
- insertions;
- deletions.

The roots also include the anagram pairs `angel/glean` and `listen/silent`.
Their byte bags are identical, so the task explicitly penalizes an embedding
that gains shift tolerance by discarding order.

Every model receives prompts such as:

```text
<bos> classify netxwork -> NETWORK_FAMILY
```

The model is a two-layer causal Transformer. The final causal state predicts
the next label. Dense, Kronecker, and Fourier variants receive identical
Transformer initialization and training batches; only their input embedding is
different.

This task asks a narrow question:

> Can a fixed surface-form codec generalize from trained word tokens to unseen
> spelling variants better than an untrained dense row?

It does not measure open-domain language modelling, semantics, factual recall,
or scaling behaviour.

## 10. Run everything

The repository already contains an isolated `.venv` with the dependencies.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python audit_embeddings.py
.venv/bin/python train_experiment.py --steps 200 --output results/toy_results_v2.json
```

The experiment writes `results/toy_results_v2.json`, including parameter counts,
learning curves, accuracy by typo category and Fourier positional kernels. It
trains full-, low-, and mixed-spectrum Fourier variants rather than assuming
that the proposed mixed spectrum must win.

The checked run is summarized for humans in `RESULTS.md`.

### Interactive web app

The zero-dependency explainer in `webapp/` now focuses entirely on the proposed
solution. It includes:

- a 90-second visual path from UTF-8 bytes to real cosine/sine coordinates;
- a live two-token studio with typo, swap, anagram, and long-UTF-8 presets;
- interactive spectrum and identity-guard controls;
- an animated phasor view and a positional-kernel plot;
- an interactive rank-versus-`K` chart;
- the 5,000-word streaming audit, scoped training evidence, theorem, and an
  explicit safety contract.

On macOS, double-click `start-webapp.command`. It starts the correct local
server, chooses another port if 8000 is occupied, disables stale browser cache,
and opens Google Chrome automatically.

Or launch it from a terminal in the project directory:

```bash
python3 start_webapp.py
```

Keep that terminal open while using the app. The launcher prints the exact URL
(normally `http://127.0.0.1:8000/`). Chrome receives no-cache headers, so edits
appear without stale CSS or JavaScript. Use the studio sliders to see how the
frequency bank controls locality and how the fingerprint lane adds an identity
gap.

### Robustness experiments

The larger checks are separate from the toy training loop:

```bash
.venv/bin/python stress_benchmark.py --words 5000
.venv/bin/python rank_sweep.py --words 2000
.venv/bin/python regression_benchmark.py --steps 200
```

The stress benchmark scans every distinct pair with bounded memory, reports
real edit-pair geometry, checks collisions at several precisions, and logs the
fingerprint seed search. The rank sweep shows how effective rank changes as
`K` increases. The regression benchmark is a deterministic guard against a
major loss of typo locality.

The implemented ablation order is:

```text
full spectrum   -> strongest order sensitivity
low spectrum    -> strongest shift locality
mixed spectrum  -> proposed balance
learned spectrum with a diversity regularizer
learned spectrum + residual MLP + contrastive margin
```

## 11. What would count as research evidence

A serious study should keep the tokenizer, Transformer, data order, optimizer,
parameter budget and output head controlled, then compare:

1. dense tied BPE;
2. dense untied BPE;
3. original Kronecker;
4. full Fourier rotation of Kronecker as an equivalence control;
5. compressed Fourier at several `K` values and spectra.
6. collision-safe v2 fixed, learned-spectrum, and nonlinear variants.

It should report validation NLL, runtime, collisions, effective rank,
substitution/transposition/insertion/deletion robustness, multilingual results,
and mixture-shift experiments with the shared projection both trainable and
frozen.

The proposed claim is therefore deliberately modest:

> MS-RFBE is a compressed approximation to byte-position binding whose
> frequency spectrum explicitly controls the trade-off between exact order and
> positional locality.

Whether that trade-off improves a language model is an empirical question—the
experiment, not the equations, must answer it.
