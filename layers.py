"""Layers, with the backward pass derived rather than asserted.

Every layer implements the same contract:

    forward(x, training) -> out       caches whatever backward needs
    backward(grad_out)   -> grad_in   accumulates parameter gradients

``grad_out`` is always ``dL/d(output)`` and the return is always ``dL/d(input)``.
That uniformity is what makes the chain rule composable: the network runs
backward by handing each layer the gradient from the one after it.

Every derivation below is checked numerically in ``tests/test_gradients.py``
against central finite differences. A derivation that is merely written down is
a hypothesis; one that survives gradient checking at 1e-9 relative error is a
result.
"""

from __future__ import annotations

import numpy as np

from .init import get_initializer

__all__ = [
    "Layer",
    "Linear",
    "ReLU",
    "LeakyReLU",
    "Tanh",
    "Sigmoid",
    "Dropout",
    "BatchNorm1d",
    "Conv2D",
    "MaxPool2D",
    "Flatten",
]


class Layer:
    """Base class. Stateless layers need only forward/backward."""

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}
        self.training = True

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for k in self.grads:
            self.grads[k].fill(0.0)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------


class Linear(Layer):
    r"""Fully connected layer: :math:`y = xW + b`.

    Shapes: ``x`` is ``(N, in)``, ``W`` is ``(in, out)``, ``b`` is ``(out,)``.

    **Derivation.** With :math:`y_{nj} = \sum_i x_{ni} W_{ij} + b_j`:

    .. math::
        \frac{\partial L}{\partial W_{ij}}
          = \sum_n \frac{\partial L}{\partial y_{nj}} x_{ni}
          \;\Rightarrow\; dW = x^\top \, dy

        \frac{\partial L}{\partial b_j}
          = \sum_n \frac{\partial L}{\partial y_{nj}}
          \;\Rightarrow\; db = \mathrm{sum}(dy, \text{axis}=0)

        \frac{\partial L}{\partial x_{ni}}
          = \sum_j \frac{\partial L}{\partial y_{nj}} W_{ij}
          \;\Rightarrow\; dx = dy \, W^\top

    The bias gradient sums over the batch because ``b`` is *broadcast* across
    it — one parameter influencing every row, so its gradient collects a
    contribution from each. Forgetting that sum is the single most common
    backprop bug, and it fails silently: shapes still broadcast, training still
    runs, the model just learns worse than it should.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he_normal",
        bias: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.params["W"] = get_initializer(init)(in_features, out_features, rng)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.use_bias = bias
        if bias:
            # Biases start at zero. They are not subject to the symmetry problem
            # (the weights already break it) and a nonzero start is just an
            # arbitrary offset to unlearn.
            self.params["b"] = np.zeros(out_features)
            self.grads["b"] = np.zeros(out_features)
        self.in_features = in_features
        self.out_features = out_features
        self._x: np.ndarray | None = None

    def forward(self, x, training=True):
        self._x = x
        out = x @ self.params["W"]
        if self.use_bias:
            out = out + self.params["b"]
        return out

    def backward(self, grad):
        x = self._x
        assert x is not None, "backward() called before forward()"
        self.grads["W"] += x.T @ grad
        if self.use_bias:
            self.grads["b"] += grad.sum(axis=0)
        return grad @ self.params["W"].T

    def __repr__(self):
        return f"Linear({self.in_features}, {self.out_features})"


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


class ReLU(Layer):
    r"""``max(0, x)``.

    Derivative is 1 where ``x > 0`` and 0 elsewhere. At exactly zero it is
    undefined; the convention is to use 0, and the choice is irrelevant in
    practice because hitting the kink exactly has measure zero in float
    arithmetic.

    It matters for *gradient checking*, though. Finite differences straddle the
    kink whenever ``|x| < h``, and there the numerical gradient is a chord
    across a corner while the analytic one is a one-sided slope. They disagree,
    and the disagreement is real rather than a bug. ``gradcheck.py`` handles
    this explicitly instead of loosening the tolerance until it passes.
    """

    def __init__(self):
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x, training=True):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad):
        return grad * self._mask


class LeakyReLU(Layer):
    r"""``x if x > 0 else αx``.

    Fixes "dying ReLU": a unit whose pre-activation is negative for every input
    receives exactly zero gradient forever and is permanently dead. A small
    negative slope keeps a path for gradient to flow back.
    """

    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = alpha
        self._x: np.ndarray | None = None

    def forward(self, x, training=True):
        self._x = x
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, grad):
        return grad * np.where(self._x > 0, 1.0, self.alpha)

    def __repr__(self):
        return f"LeakyReLU(alpha={self.alpha})"


class Tanh(Layer):
    r"""``tanh(x)``, with derivative ``1 - tanh²(x)``.

    Caching the *output* rather than the input is the point: the derivative is
    expressible in terms of the output, so there is no need to recompute the
    forward function during backward.
    """

    def __init__(self):
        super().__init__()
        self._out: np.ndarray | None = None

    def forward(self, x, training=True):
        self._out = np.tanh(x)
        return self._out

    def backward(self, grad):
        return grad * (1.0 - self._out**2)


class Sigmoid(Layer):
    r"""``1/(1+e^{-x})``, derivative ``σ(x)(1-σ(x))``.

    Computed in two branches to avoid overflow: ``exp(-x)`` overflows for large
    negative ``x``, so that branch is rewritten as ``e^x/(1+e^x)``. Both are
    algebraically identical and only one is numerically safe on each side.

    Note the derivative peaks at 0.25 and decays toward zero in both tails. Ten
    stacked sigmoids multiply gradients by at most ``0.25^10 ≈ 1e-6``, which is
    the vanishing gradient problem in one line — and the reason ReLU replaced it.
    """

    def __init__(self):
        super().__init__()
        self._out: np.ndarray | None = None

    def forward(self, x, training=True):
        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        e = np.exp(x[~pos])
        out[~pos] = e / (1.0 + e)
        self._out = out
        return out

    def backward(self, grad):
        return grad * self._out * (1.0 - self._out)


# ---------------------------------------------------------------------------
# Regularization / normalization
# ---------------------------------------------------------------------------


class Dropout(Layer):
    r"""Inverted dropout.

    Zeroes each activation independently with probability ``p`` during training,
    then divides the survivors by ``1 - p``.

    That division is the "inverted" part and it is what makes inference free.
    Without it, training-time activations have expectation ``(1-p)·x`` while
    test-time activations have expectation ``x``, so every downstream layer sees
    a differently-scaled input at test time than it was trained on. The
    alternative fix — scaling at test time instead — puts a branch in the
    inference path, which is why nobody does it that way any more.

    At evaluation the layer is exactly the identity, which is why ``training``
    must be threaded through the forward pass. Forgetting to switch modes is a
    classic bug that produces mysteriously noisy validation metrics.
    """

    def __init__(self, p: float = 0.5, seed: int | None = None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout p must be in [0, 1)")
        self.p = p
        self.rng = np.random.default_rng(seed)
        self._mask: np.ndarray | None = None

    def forward(self, x, training=True):
        if not training or self.p == 0.0:
            self._mask = None
            return x
        self._mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * self._mask

    def backward(self, grad):
        return grad if self._mask is None else grad * self._mask

    def __repr__(self):
        return f"Dropout(p={self.p})"


class BatchNorm1d(Layer):
    r"""Batch normalization over the feature axis.

    Normalizes each feature to zero mean and unit variance across the batch,
    then applies a learned affine transform ``γ·x̂ + β`` so the layer can undo
    the normalization if that is what helps.

    **Derivation.** The subtlety is that ``μ`` and ``σ²`` are themselves
    functions of every element of the batch, so ``x_i`` influences the output
    through three paths: directly, via the mean, and via the variance. Writing
    :math:`\hat{x} = (x - \mu)/\sqrt{\sigma^2 + \epsilon}` and collecting terms:

    .. math::
        \frac{\partial L}{\partial x_i} = \frac{1}{N\sqrt{\sigma^2+\epsilon}}
        \left( N \frac{\partial L}{\partial \hat{x}_i}
        - \sum_j \frac{\partial L}{\partial \hat{x}_j}
        - \hat{x}_i \sum_j \frac{\partial L}{\partial \hat{x}_j}\hat{x}_j \right)

    The two sums are exactly the mean-path and variance-path corrections.
    Dropping them — treating ``μ`` and ``σ²`` as constants — gives a gradient
    that is wrong but plausible-looking, and training still *works*, just worse.
    Gradient checking catches it instantly; a training curve does not.

    At evaluation, running averages replace the batch statistics. Without this
    the prediction for one input would depend on which other inputs happened to
    be batched with it, which is absurd for inference and makes batch size 1
    undefined.
    """

    def __init__(self, n_features: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.params["gamma"] = np.ones(n_features)
        self.params["beta"] = np.zeros(n_features)
        self.grads["gamma"] = np.zeros(n_features)
        self.grads["beta"] = np.zeros(n_features)
        self.running_mean = np.zeros(n_features)
        self.running_var = np.ones(n_features)
        self.momentum = momentum
        self.eps = eps
        self.n_features = n_features
        self._cache: tuple | None = None

    def forward(self, x, training=True):
        if training:
            mu = x.mean(axis=0)
            var = x.var(axis=0)
            # Running stats are buffers, not parameters: updated by observation,
            # never by the optimizer.
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mu, var = self.running_mean, self.running_var

        std = np.sqrt(var + self.eps)
        x_hat = (x - mu) / std
        out = self.params["gamma"] * x_hat + self.params["beta"]
        self._cache = (x_hat, std, x.shape[0], training)
        return out

    def backward(self, grad):
        assert self._cache is not None, "backward() called before forward()"
        x_hat, std, N, was_training = self._cache

        self.grads["gamma"] += (grad * x_hat).sum(axis=0)
        self.grads["beta"] += grad.sum(axis=0)

        dx_hat = grad * self.params["gamma"]

        if not was_training:
            # Frozen statistics: mu and var are constants rather than functions
            # of the batch, so the two correction terms vanish and the layer is
            # just a fixed affine map. This path is what frozen-BN fine-tuning
            # uses, and it is also what makes eval-mode gradient checking
            # possible at all — in training mode the loss depends on the whole
            # batch jointly, so perturbing one input changes every output and
            # finite differences measure something other than the per-sample
            # gradient.
            return dx_hat / std

        return (
            N * dx_hat
            - dx_hat.sum(axis=0)
            - x_hat * (dx_hat * x_hat).sum(axis=0)
        ) / (N * std)

    def __repr__(self):
        return f"BatchNorm1d({self.n_features})"


# ---------------------------------------------------------------------------
# Convolutional
# ---------------------------------------------------------------------------


def _im2col_indices(x_shape, kh, kw, padding, stride):
    """Precompute the gather indices that flatten patches into columns."""
    N, C, H, W = x_shape
    out_h = (H + 2 * padding - kh) // stride + 1
    out_w = (W + 2 * padding - kw) // stride + 1

    i0 = np.repeat(np.arange(kh), kw)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_h), out_w)
    j0 = np.tile(np.arange(kw), kh * C)
    j1 = stride * np.tile(np.arange(out_w), out_h)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), kh * kw).reshape(-1, 1)
    return k, i, j, out_h, out_w


class Conv2D(Layer):
    r"""2-D convolution via im2col.

    A convolution is a matrix multiply in disguise. Extract every ``kh×kw``
    patch into a column, stack them, and the whole layer becomes ``W @ cols``.
    That trades memory (patches overlap, so pixels are duplicated) for the
    ability to use a tuned GEMM, and it is why the naive quadruple loop is
    orders of magnitude slower despite doing the same arithmetic.

    Backward reverses the transform. ``dW`` is the same GEMM against the cached
    columns; ``dx`` scatters gradient back to pixel positions with
    ``np.add.at``, which **accumulates** rather than assigns. That accumulation
    is essential and easy to get wrong: a pixel appearing in several overlapping
    patches receives a gradient contribution from each, and plain indexed
    assignment would keep only the last one.

    Correctness here is entirely established by gradient checking. The index
    arithmetic is far too fiddly to trust by inspection, and a subtly wrong
    convolution still trains — just to a worse optimum.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        init: str = "he_normal",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        fan_in = in_channels * kernel_size * kernel_size
        # Reuse the same fan-in reasoning as Linear: each output element is a
        # sum over exactly fan_in inputs.
        flat = get_initializer(init)(fan_in, out_channels, rng)
        # ascontiguousarray is not cosmetic. The transpose+reshape yields a
        # non-contiguous array, which is slower in every GEMM it touches — and,
        # as gradient checking discovered the hard way, makes `ravel()` return a
        # silent copy rather than a view.
        self.params["W"] = np.ascontiguousarray(
            flat.T.reshape(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.params["b"] = np.zeros(out_channels)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self._cache = None

    def forward(self, x, training=True):
        N, C, H, W = x.shape
        p, k, s = self.padding, self.k, self.stride
        x_pad = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")

        ki, ii, jj, out_h, out_w = _im2col_indices(x.shape, k, k, p, s)
        cols = x_pad[:, ki, ii, jj]                       # (N, C*k*k, L)
        cols = cols.transpose(1, 2, 0).reshape(C * k * k, -1)

        w_flat = self.params["W"].reshape(self.out_channels, -1)
        out = w_flat @ cols + self.params["b"][:, None]
        out = out.reshape(self.out_channels, out_h, out_w, N).transpose(3, 0, 1, 2)

        self._cache = (x.shape, cols, ki, ii, jj, out_h, out_w)
        return out

    def backward(self, grad):
        x_shape, cols, ki, ii, jj, out_h, out_w = self._cache
        N, C, H, W = x_shape
        p, k = self.padding, self.k

        self.grads["b"] += grad.sum(axis=(0, 2, 3))

        g = grad.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)
        self.grads["W"] += (g @ cols.T).reshape(self.params["W"].shape)

        w_flat = self.params["W"].reshape(self.out_channels, -1)
        dcols = w_flat.T @ g                                   # (C*k*k, L*N)
        dcols = dcols.reshape(C * k * k, -1, N).transpose(2, 0, 1)

        dx_pad = np.zeros((N, C, H + 2 * p, W + 2 * p))
        # Accumulate, do not assign: overlapping patches share pixels.
        np.add.at(dx_pad, (slice(None), ki, ii, jj), dcols)
        return dx_pad if p == 0 else dx_pad[:, :, p:-p, p:-p]

    def __repr__(self):
        return f"Conv2D({self.in_channels}, {self.out_channels}, k={self.k})"


class MaxPool2D(Layer):
    r"""Max pooling.

    Backward routes the entire incoming gradient to whichever input attained the
    maximum and gives zero to the rest — max is locally the identity in its
    argmax and constant in everything else.

    Like ReLU, this is non-differentiable where two inputs tie for the maximum,
    which again matters only for gradient checking.
    """

    def __init__(self, kernel_size: int = 2, stride: int | None = None):
        super().__init__()
        self.k = kernel_size
        self.stride = stride or kernel_size
        self._cache = None

    def forward(self, x, training=True):
        N, C, H, W = x.shape
        k, s = self.k, self.stride
        out_h = (H - k) // s + 1
        out_w = (W - k) // s + 1

        # Reshape into (N, C, out_h, out_w, k, k) via strides, then max the
        # trailing axes. No Python loop over spatial positions.
        strided = np.lib.stride_tricks.as_strided(
            x,
            shape=(N, C, out_h, out_w, k, k),
            strides=(x.strides[0], x.strides[1], s * x.strides[2],
                     s * x.strides[3], x.strides[2], x.strides[3]),
        )
        flat = strided.reshape(N, C, out_h, out_w, k * k)
        argmax = flat.argmax(axis=-1)
        out = np.take_along_axis(flat, argmax[..., None], axis=-1).squeeze(-1)

        self._cache = (x.shape, argmax, out_h, out_w)
        return out

    def backward(self, grad):
        x_shape, argmax, out_h, out_w = self._cache
        N, C, H, W = x_shape
        k, s = self.k, self.stride

        dx = np.zeros(x_shape)
        di, dj = np.unravel_index(argmax, (k, k))

        n, c, oh, ow = np.meshgrid(
            np.arange(N), np.arange(C), np.arange(out_h), np.arange(out_w),
            indexing="ij",
        )
        # Overlapping windows (stride < kernel) can select the same pixel, so
        # accumulate here too.
        np.add.at(dx, (n, c, oh * s + di, ow * s + dj), grad)
        return dx

    def __repr__(self):
        return f"MaxPool2D(k={self.k}, stride={self.stride})"


class Flatten(Layer):
    """Collapse everything but the batch axis."""

    def __init__(self):
        super().__init__()
        self._shape = None

    def forward(self, x, training=True):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad):
        return grad.reshape(self._shape)
