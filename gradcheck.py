"""Gradient checking.

This module is the reason to trust anything else in the repository.

Backprop derivations are easy to get subtly wrong — a missing sum over the batch
axis, a transpose, a dropped term in the BatchNorm chain rule. Every one of those
bugs trains. Loss goes down, accuracy climbs, curves look fine. You get a model
that is merely worse than it should be, with nothing to point at.

Finite differences give an independent answer to compare against, computed
directly from the forward pass and involving none of the backward code:

.. math::
    \\frac{\\partial L}{\\partial \\theta_i} \\approx
    \\frac{L(\\theta + h e_i) - L(\\theta - h e_i)}{2h}

Three details that decide whether this works.

**Central, not forward differences.** Taylor expanding, the forward difference
carries an :math:`O(h)` truncation error while the symmetric one cancels the
quadratic term and carries :math:`O(h^2)`. At ``h = 1e-5`` that is the gap
between about 1e-5 and about 1e-10 relative accuracy — the difference between a
check that catches real bugs and one that is drowned by its own error.

**Relative, not absolute error.** A gradient of magnitude 1e-8 and one of
magnitude 1e8 cannot share an absolute tolerance. The standard form is

.. math::
    \\frac{|a - n|}{\\max(|a|, |n|, \\epsilon)}

**Kinks.** ReLU and max-pooling are non-differentiable at isolated points. When
the perturbation ``±h`` straddles such a point, the numerical gradient measures
a chord across a corner and the analytic gradient measures a one-sided slope.
They genuinely disagree, and no correct implementation makes them agree.

The wrong response is to raise the tolerance until the check passes, which is
exactly how a real bug gets hidden behind a loose threshold. The right response
is to detect the straddle and exclude that coordinate — reporting how many were
skipped, so a suspiciously high skip rate is itself visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["GradCheckResult", "check_array_gradient", "check_layer", "check_model"]


@dataclass
class GradCheckResult:
    name: str
    max_rel_error: float
    mean_rel_error: float
    n_checked: int
    n_skipped_kink: int
    worst_analytic: float = 0.0
    worst_numeric: float = 0.0
    details: dict = field(default_factory=dict)

    def passed(self, tol: float = 1e-7) -> bool:
        return self.max_rel_error < tol and self.n_checked > 0

    def __str__(self) -> str:
        flag = "PASS" if self.passed() else "FAIL"
        skip = f", {self.n_skipped_kink} kinks skipped" if self.n_skipped_kink else ""
        return (
            f"[{flag}] {self.name:<28} max rel err {self.max_rel_error:.3e}  "
            f"(mean {self.mean_rel_error:.3e}, n={self.n_checked}{skip})"
        )


def _rel_error(a: float, b: float, floor: float = 1e-12) -> float:
    """Relative error with a scale floor.

    The usual formula ``|a-n| / max(|a|,|n|)`` breaks down for coordinates whose
    gradient is near zero. Finite differences carry an *absolute* error of about
    1e-11 no matter how small the gradient is, so a coordinate with a true
    gradient of 1e-5 gets a relative error around 1e-6 while agreeing perfectly
    in every sense that matters. Judged on its own tiny scale it looks like a
    failure; it is measurement noise.

    The floor is therefore set from the typical magnitude of the gradient array
    being checked, so near-zero coordinates are judged against the scale of the
    problem rather than against themselves. This was found the hard way: the
    first version of this file reported a spurious 2.7e-7 failure on ``Linear``
    whose analytic and numeric gradients agreed to 1.2e-11.
    """
    denom = max(abs(a), abs(b), floor)
    return abs(a - b) / denom


def check_array_gradient(
    loss_fn,
    array: np.ndarray,
    analytic_grad: np.ndarray,
    h: float = 1e-5,
    n_samples: int = 60,
    kink_probe: bool = True,
    scale_floor: float = 1e-3,
    seed: int = 0,
    name: str = "",
) -> GradCheckResult:
    """Compare one analytic gradient array against central differences.

    ``loss_fn`` must be a zero-argument callable that reads the *current*
    contents of ``array``; perturbations are written in place and restored.

    Only ``n_samples`` random coordinates are checked. A full check is
    O(#params) forward passes, which is hopeless for anything real — and
    unnecessary, since a systematic derivation error shows up in essentially
    every coordinate. Random sampling catches it with the first few.

    ``kink_probe`` compares the two one-sided differences against each other.
    On a smooth function they agree to O(h); a large disagreement means the
    perturbation crossed a corner, and that coordinate is excluded.

    ``scale_floor`` sets the relative-error denominator floor as a fraction of
    the RMS gradient magnitude; see :func:`_rel_error`.
    """
    rng = np.random.default_rng(seed)
    flat_grad = analytic_grad.ravel()

    n = array.size
    idx = rng.choice(n, size=min(n_samples, n), replace=False)

    rms = float(np.sqrt(np.mean(analytic_grad.astype(float) ** 2)))
    floor = max(scale_floor * rms, 1e-12)

    errors = []
    skipped = 0
    perturbation_had_no_effect = 0
    worst = (0.0, 0.0, 0.0)

    for i in idx:
        # NOTE: `array.flat[i]` rather than `array.ravel()[i]`.
        #
        # `ravel()` returns a *view* only when the array is contiguous, and a
        # silent *copy* otherwise. Conv2D builds its kernel by transposing and
        # reshaping, which yields a non-contiguous array — so writes went to a
        # throwaway copy, the layer never saw the perturbation, every numerical
        # gradient came back as exactly zero, and the harness confidently
        # reported that a correct convolution was 100% wrong.
        #
        # `.flat` always writes through to the original. The counter below
        # catches the general class of failure regardless of cause.
        original = array.flat[i]

        array.flat[i] = original + h
        loss_plus = loss_fn()
        array.flat[i] = original - h
        loss_minus = loss_fn()
        array.flat[i] = original

        if loss_plus == loss_minus:
            # Either this parameter genuinely does not affect the loss, or the
            # perturbation is not reaching the computation. Both are worth
            # surfacing rather than silently scoring as a mismatch.
            perturbation_had_no_effect += 1

        if kink_probe:
            loss_0 = loss_fn()
            right = (loss_plus - loss_0) / h
            left = (loss_0 - loss_minus) / h
            scale = max(abs(right), abs(left), 1e-8)
            # On a smooth function the one-sided slopes agree to O(h). A gross
            # disagreement means a corner sits inside the interval.
            if abs(right - left) / scale > 0.1:
                skipped += 1
                continue

        numeric = (loss_plus - loss_minus) / (2 * h)
        analytic = flat_grad[i]
        err = _rel_error(analytic, numeric, floor)
        errors.append(err)
        if err > worst[0]:
            worst = (err, analytic, numeric)

    if not errors:
        return GradCheckResult(name, float("inf"), float("inf"), 0, skipped)

    return GradCheckResult(
        name=name,
        max_rel_error=float(np.max(errors)),
        mean_rel_error=float(np.mean(errors)),
        n_checked=len(errors),
        n_skipped_kink=skipped,
        worst_analytic=float(worst[1]),
        worst_numeric=float(worst[2]),
        details={
            "grad_rms": rms,
            "floor": floor,
            "n_no_effect": perturbation_had_no_effect,
        },
    )


def check_layer(
    layer,
    x: np.ndarray,
    h: float = 1e-5,
    n_samples: int = 60,
    seed: int = 0,
) -> dict[str, GradCheckResult]:
    """Check every parameter gradient and the input gradient of one layer.

    The scalar objective is ``sum(out * random_weights)`` with fixed weights.
    A random projection rather than ``sum(out)`` matters: summing can mask
    errors that cancel across output coordinates, which is precisely the shape
    of a transpose bug.
    """
    rng = np.random.default_rng(seed)
    layer.training = True

    out_shape = layer.forward(x.copy(), training=True).shape
    w = rng.normal(size=out_shape)

    def loss_of(inp):
        def f():
            return float((layer.forward(inp, training=True) * w).sum())
        return f

    # Analytic pass.
    layer.zero_grad()
    out = layer.forward(x.copy(), training=True)
    dx = layer.backward(w.copy())

    results: dict[str, GradCheckResult] = {}

    for pname, param in layer.params.items():
        results[pname] = check_array_gradient(
            loss_of(x.copy()),
            param,
            layer.grads[pname],
            h=h,
            n_samples=n_samples,
            seed=seed,
            name=f"{type(layer).__name__}.{pname}",
        )

    x_copy = x.copy()
    results["input"] = check_array_gradient(
        loss_of(x_copy),
        x_copy,
        dx,
        h=h,
        n_samples=n_samples,
        seed=seed + 1,
        name=f"{type(layer).__name__}.input",
    )
    return results


def check_model(
    model,
    x: np.ndarray,
    y: np.ndarray,
    loss_fn,
    h: float = 1e-5,
    n_samples: int = 40,
    seed: int = 0,
) -> dict[str, GradCheckResult]:
    """End-to-end check of every parameter in a composed network.

    Layer-wise checks verify each derivation in isolation. This verifies that
    they *compose* — that gradients are threaded through in the right order and
    nothing is dropped between layers. Both are needed: a correct set of layers
    wired up wrongly fails only here.

    Dropout and BatchNorm are put in eval mode. Both are stochastic or
    batch-dependent in training mode, so the loss is not a deterministic
    function of the parameters and finite differences are meaningless.
    """
    model.eval()

    def objective():
        logits = model.forward(x, training=False)
        return loss_fn(logits, y)[0]

    model.zero_grad()
    logits = model.forward(x, training=False)
    _, dlogits = loss_fn(logits, y)
    model.backward(dlogits)

    results = {}
    for i, layer in enumerate(model.layers):
        for pname, param in layer.params.items():
            key = f"{i}:{type(layer).__name__}.{pname}"
            results[key] = check_array_gradient(
                objective,
                param,
                layer.grads[pname],
                h=h,
                n_samples=n_samples,
                seed=seed + i,
                name=key,
            )
    return results
