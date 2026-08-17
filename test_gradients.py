"""Gradient checks.

If these pass, every backward derivation in ``nn/layers.py`` is correct. That is
a much stronger statement than "the loss went down", which is compatible with
several genuinely wrong gradients.

Tolerance is 1e-7 on the scale-adjusted relative error. With central differences
at ``h = 1e-5``, truncation error is O(h²) ≈ 1e-10 and roundoff is
O(ε_machine/h) ≈ 1e-11, so a correct implementation lands around 1e-9 or 1e-10.
A tolerance of 1e-7 therefore leaves two orders of magnitude of headroom while
still being far tighter than any real bug could hide under: a dropped batch-sum
or a missing chain-rule term produces relative errors of order 1, not 1e-6.
"""

from __future__ import annotations

import numpy as np
import pytest

from nn import (
    BatchNorm1d,
    BinaryCrossEntropy,
    Conv2D,
    Dropout,
    Flatten,
    LeakyReLU,
    Linear,
    MaxPool2D,
    MSE,
    ReLU,
    Sequential,
    Sigmoid,
    SoftmaxCrossEntropy,
    Tanh,
)
from nn.gradcheck import check_array_gradient, check_layer, check_model

TOL = 1e-7


def rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Individual layers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,make_layer,shape",
    [
        ("linear", lambda: Linear(6, 4, seed=1), (8, 6)),
        ("linear_nobias", lambda: Linear(5, 3, bias=False, seed=1), (7, 5)),
        ("linear_wide", lambda: Linear(20, 15, seed=2), (12, 20)),
        ("relu", ReLU, (8, 5)),
        ("leaky_relu", lambda: LeakyReLU(0.1), (8, 5)),
        ("tanh", Tanh, (8, 5)),
        ("sigmoid", Sigmoid, (8, 5)),
        ("batchnorm", lambda: BatchNorm1d(5), (16, 5)),
        ("batchnorm_wide", lambda: BatchNorm1d(12), (32, 12)),
        ("flatten", Flatten, (4, 2, 3, 3)),
        ("conv_pad", lambda: Conv2D(2, 3, 3, padding=1, seed=2), (4, 2, 6, 6)),
        ("conv_nopad", lambda: Conv2D(2, 4, 3, seed=3), (3, 2, 7, 7)),
        ("conv_stride", lambda: Conv2D(2, 3, 3, stride=2, seed=5), (4, 2, 7, 7)),
        ("conv_1ch", lambda: Conv2D(1, 5, 3, padding=1, seed=7), (4, 1, 8, 8)),
        ("maxpool", lambda: MaxPool2D(2), (4, 2, 6, 6)),
        ("maxpool_k3", lambda: MaxPool2D(3), (3, 2, 9, 9)),
    ],
)
def test_layer_gradients(name, make_layer, shape):
    """Analytic gradients must match central differences for every layer."""
    x = rng(11).normal(size=shape)
    results = check_layer(make_layer(), x, n_samples=50, seed=3)

    for key, res in results.items():
        assert res.n_checked > 0, f"{name}.{key}: nothing was checked"
        assert res.max_rel_error < TOL, (
            f"{name}.{key}: rel err {res.max_rel_error:.3e} "
            f"(analytic {res.worst_analytic:.6e} vs numeric {res.worst_numeric:.6e})"
        )


def test_relu_kinks_are_detected_not_ignored(gen=None):
    """The kink probe must actually fire on a non-differentiable point.

    Gradient checking ReLU near zero *should* disagree — the numerical gradient
    measures a chord across a corner while the analytic one takes a one-sided
    slope. A harness that reports a clean pass here is not detecting kinks; it
    is hiding them behind a loose tolerance, and that same looseness would hide
    a real bug.
    """
    # Inputs deliberately concentrated within ±h of zero.
    x = rng(1).normal(size=(20, 8)) * 1e-6
    results = check_layer(ReLU(), x, n_samples=60, seed=2)
    assert results["input"].n_skipped_kink > 0, "kink probe failed to fire"


def test_perturbation_actually_reaches_the_parameter():
    """Guard against the silent-copy failure that produced a false negative.

    ``ravel()`` returns a view for contiguous arrays and a *copy* otherwise.
    Perturbing the copy leaves the computation untouched, every numerical
    gradient comes back exactly zero, and the harness reports a correct layer as
    100% wrong. Conv2D built its kernel via transpose+reshape and hit exactly
    this.
    """
    layer = Conv2D(2, 3, 3, padding=1, seed=2)
    assert layer.params["W"].flags["C_CONTIGUOUS"], "kernel must be contiguous"

    x = rng(4).normal(size=(4, 2, 6, 6))
    res = check_layer(layer, x, n_samples=30, seed=1)
    assert res["W"].details["n_no_effect"] == 0, (
        "perturbations are not reaching the parameter"
    )


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_softmax_cross_entropy_gradient():
    logits = rng(5).normal(size=(12, 6))
    y = rng(6).integers(0, 6, size=12)
    loss_fn = SoftmaxCrossEntropy()
    _, grad = loss_fn(logits, y)

    res = check_array_gradient(
        lambda: loss_fn(logits, y)[0], logits, grad, n_samples=50, seed=2
    )
    assert res.max_rel_error < TOL, res


def test_softmax_cross_entropy_accepts_one_hot():
    logits = rng(5).normal(size=(10, 4))
    idx = rng(6).integers(0, 4, size=10)
    onehot = np.eye(4)[idx]
    loss_fn = SoftmaxCrossEntropy()

    l1, g1 = loss_fn(logits, idx)
    l2, g2 = loss_fn(logits, onehot)
    assert l1 == pytest.approx(l2)
    assert np.allclose(g1, g2)


def test_binary_cross_entropy_gradient():
    logits = rng(7).normal(size=(15, 1))
    y = rng(8).integers(0, 2, size=15)
    loss_fn = BinaryCrossEntropy()
    _, grad = loss_fn(logits, y)

    res = check_array_gradient(
        lambda: loss_fn(logits, y)[0], logits, grad, n_samples=15, seed=3
    )
    assert res.max_rel_error < TOL, res


def test_mse_gradient():
    pred = rng(9).normal(size=(10, 3))
    y = rng(10).normal(size=(10, 3))
    loss_fn = MSE()
    _, grad = loss_fn(pred, y)

    res = check_array_gradient(
        lambda: loss_fn(pred, y)[0], pred, grad, n_samples=30, seed=4
    )
    assert res.max_rel_error < TOL, res


def test_softmax_is_numerically_stable_at_extreme_logits():
    """The fused form must survive inputs that overflow the naive one."""
    from nn.losses import softmax

    extreme = np.array([[1000.0, 999.0, -1000.0], [-5000.0, -5001.0, -4999.0]])
    p = softmax(extreme)
    assert np.all(np.isfinite(p))
    assert np.allclose(p.sum(axis=1), 1.0)

    # The naive computation genuinely fails here, which is why fusing matters.
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(extreme) / np.exp(extreme).sum(axis=1, keepdims=True)
    assert not np.all(np.isfinite(naive))


def test_cross_entropy_loss_is_finite_when_confidently_wrong():
    """Where the unfused version would divide by ~0 and blow up."""
    logits = np.array([[50.0, -50.0]])
    y = np.array([1])  # the model is maximally confident and wrong
    loss, grad = SoftmaxCrossEntropy()(logits, y)
    assert np.isfinite(loss) and loss > 50
    assert np.all(np.isfinite(grad))
    assert np.all(np.abs(grad) <= 1.0)


# ---------------------------------------------------------------------------
# Composed models
# ---------------------------------------------------------------------------


def test_mlp_end_to_end_gradients():
    """Layer-wise checks verify derivations; this verifies they compose."""
    model = Sequential(
        Linear(8, 16, seed=1),
        Tanh(),
        Linear(16, 12, seed=2),
        Tanh(),
        Linear(12, 4, seed=3),
    )
    x = rng(20).normal(size=(10, 8))
    y = rng(21).integers(0, 4, size=10)

    for key, res in check_model(model, x, y, SoftmaxCrossEntropy(), n_samples=30).items():
        assert res.max_rel_error < TOL, f"{key}: {res}"


def test_mlp_with_batchnorm_end_to_end():
    model = Sequential(
        Linear(8, 16, seed=1),
        BatchNorm1d(16),
        Tanh(),
        Linear(16, 4, seed=2),
    )
    x = rng(22).normal(size=(16, 8))
    y = rng(23).integers(0, 4, size=16)

    for key, res in check_model(model, x, y, SoftmaxCrossEntropy(), n_samples=30).items():
        assert res.max_rel_error < TOL, f"{key}: {res}"


def test_cnn_end_to_end_gradients():
    model = Sequential(
        Conv2D(1, 4, 3, padding=1, seed=1),
        Tanh(),
        MaxPool2D(2),
        Conv2D(4, 6, 3, padding=1, seed=2),
        Tanh(),
        Flatten(),
        Linear(6 * 4 * 4, 10, seed=3),
    )
    x = rng(24).normal(size=(6, 1, 8, 8))
    y = rng(25).integers(0, 10, size=6)

    for key, res in check_model(model, x, y, SoftmaxCrossEntropy(), n_samples=25).items():
        assert res.max_rel_error < TOL, f"{key}: {res}"


# ---------------------------------------------------------------------------
# Mode switching
# ---------------------------------------------------------------------------


def test_dropout_is_identity_in_eval_mode():
    d = Dropout(0.5, seed=1)
    x = rng(30).normal(size=(20, 10))
    assert np.allclose(d.forward(x, training=False), x)


def test_dropout_preserves_expectation_in_training():
    """Inverted scaling means train and eval activations have the same mean.

    Without dividing by ``1-p``, training activations would be scaled down by
    that factor and every downstream layer would see a different input
    distribution at test time than it was trained on.
    """
    d = Dropout(0.5, seed=2)
    x = np.ones((4000, 20))
    out = d.forward(x, training=True)
    assert out.mean() == pytest.approx(1.0, abs=0.02)


def test_batchnorm_uses_running_stats_in_eval():
    """Inference must not depend on which other samples share the batch."""
    bn = BatchNorm1d(4)
    train_x = rng(31).normal(loc=5.0, scale=2.0, size=(200, 4))
    for _ in range(50):
        bn.forward(train_x, training=True)

    assert np.allclose(bn.running_mean, 5.0, atol=0.5)
    assert np.allclose(bn.running_var, 4.0, atol=1.5)

    # Same input, different batch companions: eval output must be unchanged.
    probe = rng(32).normal(size=(1, 4))
    alone = bn.forward(probe, training=False)
    companions = rng(33).normal(loc=-20.0, size=(31, 4))
    together = bn.forward(np.vstack([probe, companions]), training=False)[:1]
    assert np.allclose(alone, together)


def test_model_mode_propagates_to_all_layers():
    model = Sequential(Linear(4, 8, seed=1), Dropout(0.5, seed=2), BatchNorm1d(8))
    model.eval()
    assert all(not l.training for l in model.layers)
    model.train()
    assert all(l.training for l in model.layers)
