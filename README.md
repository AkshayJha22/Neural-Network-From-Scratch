# nn-from-scratch

A neural network library in NumPy — layers, losses, optimizers, and a CNN —
where every backward pass is **verified against finite differences** rather than
assumed correct.

```
| layer             | parameter | max rel. error |
|-------------------|-----------|----------------|
| Linear            | W         | 2.01e-10       |
| BatchNorm1d       | input     | 3.11e-09       |
| Conv2D (pad=1)    | W         | 2.48e-09       |
| Conv2D (stride=2) | input     | 1.58e-09       |
| MaxPool2D         | input     | 1.44e-09       |
```

Worst case across every layer and parameter: **1.95e-08**.

That table is the point of the project. Backprop derivations fail *quietly* — a
missing sum over the batch axis, a dropped term in the BatchNorm chain rule, a
transposed matrix. Every one of those still trains. Loss goes down, accuracy
climbs, the curves look fine, and you ship a model that is merely worse than it
should be with nothing to point at.

Gradient checking turns "I think this derivation is right" into a measurement.

---

## Quick start

```bash
pip install -r requirements.txt
pytest -q                              # 52 tests
python experiments/run_experiments.py  # ~40s, writes RESULTS.md + figures/
```

Full output: [`RESULTS.md`](RESULTS.md). Figures in `figures/`.

## Results on `sklearn.load_digits`

| model | parameters | test accuracy |
|---|---|---|
| this library, MLP | 17,226 | 0.9733 |
| **this library, CNN** | 18,346 | **0.9867** |
| sklearn `MLPClassifier` | ~17,024 | 0.9711 |

The CNN — convolution, im2col, max-pooling, and their backward passes all
written here — beats sklearn's reference MLP. Speed is not the comparison worth
making (sklearn's backend is compiled, this is pure NumPy); matching a reference
implementation's *accuracy* is what suggests the gradients, optimizer, and
training loop are all correct together.

---

## What's implemented

**Layers** — Linear, ReLU, LeakyReLU, Tanh, Sigmoid, Dropout, BatchNorm1d,
Conv2D (im2col, arbitrary stride and padding), MaxPool2D, Flatten.
**Losses** — softmax cross-entropy and binary cross-entropy, both fused with
their activation; MSE.
**Optimizers** — SGD with momentum and Nesterov, Adam/AdamW with bias
correction; step and cosine schedules; global-norm gradient clipping.
**Initialization** — He, Xavier, LeCun, plus deliberately broken controls.

Every backward pass is derived in its docstring and checked numerically.

---

## Three things worth understanding

### Gradient checking, done honestly

```
∂L/∂θᵢ ≈ [L(θ + hεᵢ) − L(θ − hεᵢ)] / 2h
```

**Central, not forward differences.** Taylor expansion shows the forward
difference carries O(h) truncation error while the symmetric one cancels the
quadratic term and carries O(h²). At h=1e-5 that is the difference between ~1e-5
and ~1e-10 accuracy — between a check that finds bugs and one drowned in its own
error.

**Kinks are excluded, not tolerated.** ReLU and max-pooling are
non-differentiable at isolated points. When a ±h perturbation straddles one, the
numerical gradient measures a chord across a corner while the analytic one takes
a one-sided slope. They *genuinely* disagree, and no correct implementation makes
them agree.

The tempting fix is to raise the tolerance until it passes — which is exactly how
a real bug hides. Instead the harness probes both one-sided differences against
each other, and where they diverge it skips that coordinate and reports the count.

### Initialization is a variance argument, not a heuristic

![initialization](figures/01_init_variance.png)

For `y = Wx` with `fan_in` inputs, `Var(y) = fan_in · σ² · Var(x)`. Stack L
layers and the signal scales by `(fan_in · σ²)^L` — exponential in depth unless
`σ² = 1/fan_in`.

ReLU zeroes negative pre-activations, discarding roughly half the variance, so
it needs `σ² = 2/fan_in`. That factor of 2 is the entire difference between He
and Xavier. Measured across twelve layers: He stays within ~2× of its input,
Xavier decays four orders of magnitude, and N(0,1) explodes to 1e21.

### Fusing softmax with cross-entropy is a stability fix, not an optimization

The gradient of cross-entropy w.r.t. the softmax *output* contains `−y/p`. When
the model is confidently wrong, `p → 0` and it explodes. Compose the two
Jacobians analytically and the whole thing collapses:

```
∂L/∂z = p − y
```

No division, bounded in [−1, 1]. The catastrophic term was an artifact of
splitting the computation, not a property of the problem — which generalizes:
numerical stability is usually recovered by simplifying symbolically *before*
evaluating.

---

## What broke

**Three assumptions failed on first run. All three were mine, not the code's.**

### 1. My gradient checker reported a correct convolution as 100% wrong

`Conv2D.W` came back with relative error of exactly 1.0 — the signature of a
numerical gradient that is identically zero.

The cause was in the *harness*. It perturbed parameters via `array.ravel()[i]`,
and **`ravel()` returns a view only for contiguous arrays and a silent copy
otherwise.** Conv2D builds its kernel by transposing and reshaping, which yields
a non-contiguous array — so every perturbation went to a throwaway copy, the
layer never saw it, and the tool confidently condemned correct code.

Fixed by using `array.flat[i]`, which always writes through, plus a counter that
flags any coordinate where perturbation left the loss unchanged. A verification
tool that can silently fail to verify is worse than no tool.

### 2. A "failing" gradient that agreed to 1.2e-11

`Linear.input` reported 2.7e-07 against a 1e-7 tolerance. The analytic and
numerical values were `-4.4705338e-05` and `-4.4705350e-05` — agreeing to 1.2e-11
absolutely.

Finite differences carry *absolute* error around 1e-11 regardless of gradient
magnitude, so a coordinate with a genuinely tiny gradient can never be measured
to tight *relative* precision. Judging it on its own scale measures noise. The
denominator now has a floor set from the RMS gradient of the array, so near-zero
coordinates are judged against the scale of the problem.

### 3. BatchNorm made things worse, and Adam's bias was 3× not 30×

I wrote a test asserting BatchNorm improves accuracy on a deep network. It fails.
BatchNorm is *worse* at every well-tuned learning rate:

| learning rate | no BatchNorm | with BatchNorm |
|---|---|---|
| 0.05 | **0.9756** | 0.9400 |
| 0.20 | 0.0978 | **0.7422** |
| 0.50 | diverged (NaN) | **0.1844** |

The real benefit is visible in the second and third rows: the plain network
collapses to chance at lr=0.2 and diverges outright by 0.5, while the normalized
one keeps training. **BatchNorm widens the range of hyperparameters that work at
all** — a different and more useful claim than "improves accuracy."

Separately, I claimed Adam's uncorrected first step is ~30× too large. It is
`(1−β₁)/√(1−β₂) = 0.1/√0.001 = 3.1623`× too large. The correction multiplies the
numerator by 10 and the denominator by 31.6, so correcting makes the step
*smaller* by 3.16×. Both the magnitude and the direction of my claim were wrong,
and only running it revealed that.

### Bonus: regularization that silently does nothing

With **decoupled** weight decay (AdamW), the per-step shrinkage is `lr × wd`,
because the decay bypasses the adaptive `1/√v` scaling. At `lr=1e-3`, `wd=1e-2`
moves the weight norm from 22.93 to 22.75 over 800 steps — indistinguishable from
no regularization. Porting a `weight_decay` value from Adam+L2 to AdamW changes
its strength by orders of magnitude, and nothing warns you.

---

## Layout

```
nn/
  init.py        initializers, with the variance derivation
  layers.py      forward + derived backward for every layer
  losses.py      fused, numerically stable losses
  optim.py       SGD, Adam/AdamW, LR schedules
  model.py       Sequential, training loop
  gradcheck.py   finite-difference verification  ← the core
experiments/     run_experiments.py → RESULTS.md + figures/
tests/           52 tests
```

The tests worth reading are in `tests/test_gradients.py`: every layer, every
loss, and two composed networks checked end-to-end. Layer-wise checks verify each
derivation in isolation; the end-to-end checks verify they *compose*, since a
correct set of layers wired up wrongly fails only there.
#   N e u r a l - N e t w o r k - F r o m - S c r a t c h  
 