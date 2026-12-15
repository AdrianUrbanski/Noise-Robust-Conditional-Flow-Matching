"""Closed-form fields and metrics for the Gaussian-to-eight-Gaussian toy.

CPU / NumPy only, no network and no data. The target is a ring of ``k`` isotropic
Gaussians, X ~ (1/k) sum_j N(mu_j, tau^2 I_2); observations are Y = X + sigma*E and
the observed bridge is Y_t = (1-t)G + tY with G ~ N(0, I). Everything NR-CFM needs
-- the observed velocity v_t, the bridge score g_t, the posterior mean m_t(u) =
E[X | Y_t = u] and the posterior covariance -- is a Gaussian-mixture expression, so
the "learned" fields can be replaced by their exact population versions (or by
deliberately damaged ones) and each step of the method studied in isolation.

Notation follows Appendix D of the response document: rho_t^2 = sigma^2 + ((1-t)/t)^2,
b^2 = tau^2 + rho_t^2, alpha = tau^2 / b^2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

Velocity = Callable[[np.ndarray, float], np.ndarray]


@dataclass(frozen=True)
class RingMixture:
    """Equal-weight ring of isotropic Gaussians (the paper's toy: k=8, radius=2, tau=0.15)."""

    k: int = 8
    radius: float = 2.0
    tau: float = 0.15

    @property
    def centers(self) -> np.ndarray:
        angles = 2.0 * np.pi * np.arange(self.k) / self.k
        return self.radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)

    @property
    def d_min(self) -> float:
        """Smallest distance between two component centers."""
        return 2.0 * self.radius * np.sin(np.pi / self.k)

    @property
    def cov_trace(self) -> float:
        """tr Cov(X) = d tau^2 + radius^2 (the centers have zero mean)."""
        return 2.0 * self.tau**2 + self.radius**2

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n points with mode-balanced labels.

        Components are assigned in shuffled blocks of ``k``, so every prefix whose length is a
        multiple of ``k`` has exactly equal mode counts. With iid labels, the mode-count
        imbalance of a few thousand samples already puts a W2 floor of ~0.2 on this target
        (mass has to be moved between modes ~1.5 apart), which would swamp low-noise results.
        """
        blocks = -(-n // self.k)
        comp = rng.permuted(np.tile(np.arange(self.k), (blocks, 1)), axis=1).ravel()[:n]
        return self.centers[comp] + self.tau * rng.standard_normal((n, 2))


def noisy_sample(mix: RingMixture, sigma: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return mix.sample(n, rng) + sigma * rng.standard_normal((n, 2))


# ----------------------------------------------------------------------------- exact fields


def _responsibilities(points: np.ndarray, means: np.ndarray, var: float) -> np.ndarray:
    """Softmax over components of -|points - means_k|^2 / (2 var), shape (N, K)."""
    logits = -cdist(points, means, "sqeuclidean") / (2.0 * var)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def rho_sq(t: float, sigma: float) -> float:
    return sigma**2 + ((1.0 - t) / t) ** 2


def posterior_mean(mix: RingMixture, u: np.ndarray, t: float, sigma: float) -> np.ndarray:
    """m_t(u) = E[X | Y_t = u] (D.1)."""
    z = u / t
    b2 = mix.tau**2 + rho_sq(t, sigma)
    alpha = mix.tau**2 / b2
    w = _responsibilities(z, mix.centers, b2)
    return alpha * z + (1.0 - alpha) * (w @ mix.centers)


def posterior_cov_trace(mix: RingMixture, u: np.ndarray, t: float, sigma: float) -> np.ndarray:
    """tr Cov(X | Y_t = u) per state (D.2), shape (N,)."""
    z = u / t
    r2 = rho_sq(t, sigma)
    b2 = mix.tau**2 + r2
    w = _responsibilities(z, mix.centers, b2)
    mu_bar = w @ mix.centers
    spread = w @ (mix.centers**2).sum(1) - (mu_bar**2).sum(1)
    return 2.0 * mix.tau**2 * r2 / b2 + (r2 / b2) ** 2 * spread


def mode_confidence(mix: RingMixture, u: np.ndarray, t: float, sigma: float) -> np.ndarray:
    """max_k P(component k | Y_t = u): how identifiable the mode is from the state."""
    z = u / t
    b2 = mix.tau**2 + rho_sq(t, sigma)
    return _responsibilities(z, mix.centers, b2).max(axis=1)


def observed_velocity(mix: RingMixture, u: np.ndarray, t: float, sigma: float) -> np.ndarray:
    """Exact v_t(u) = E[Y - G | Y_t = u] of the observed bridge (D.4)."""
    s2 = mix.tau**2 + sigma**2
    big_b = (1.0 - t) ** 2 + t**2 * s2
    w = _responsibilities(u, t * mix.centers, big_b)
    mu_bar = w @ mix.centers
    return mu_bar + (t * s2 - (1.0 - t)) / big_b * (u - t * mu_bar)


class SmoothField:
    """Fixed random smooth vector field with unit RMS: a stand-in for network estimation error.

    A sum of ``n_feat`` random cosines with wavelength ~ ``2 pi * length``. It is independent
    of t and of the ground truth, so it adds a controlled, smooth error eps * delta(u) to v_t.
    """

    def __init__(self, seed: int = 0, n_feat: int = 32, length: float = 1.0):
        rng = np.random.default_rng(seed)
        self.w = rng.standard_normal((n_feat, 2)) / length
        self.phi = rng.uniform(0.0, 2.0 * np.pi, n_feat)
        self.a = rng.standard_normal((n_feat, 2)) / np.sqrt(n_feat)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        return np.cos(u @ self.w.T + self.phi) @ self.a


def perturbed_velocity(velocity: Velocity, field: SmoothField, eps: float) -> Velocity:
    """v_hat_t(u) = v_t(u) + eps * delta(u): an exact field with a smooth additive error."""
    return lambda u, t: velocity(u, t) + eps * field(u)


def readout_error_gain(t: float, sigma: float) -> float:
    """Linear gain of a velocity error into the NR-CFM endpoint.

    m_hat - m = (1-t) dv + t sigma^2 * (t dv)/(1-t), so |m_hat - m| ~ gain * |dv| with
    gain = (1-t) + t^2 sigma^2 / (1-t): the correction amplifies field error ~ sigma^2/(1-t_c).
    """
    return (1.0 - t) + t**2 * sigma**2 / (1.0 - t)


# ----------------------------------------------------------------------------- readouts


def bridge_score(u: np.ndarray, t: float, v: np.ndarray) -> np.ndarray:
    """g_t(u) = grad log p_t(u) = (t v - u)/(1 - t), recovered algebraically from v_t."""
    return (t * v - u) / (1.0 - t)


def bridge_extrapolation(u: np.ndarray, t: float, v: np.ndarray) -> np.ndarray:
    """E[Y | Y_t = u] = u + (1-t) v: finish the observed bridge, *no* noise correction."""
    return u + (1.0 - t) * v


def nr_cfm_readout(u: np.ndarray, t: float, v: np.ndarray, sigma: float) -> np.ndarray:
    """NR-CFM endpoint: E[Y|u] + t sigma^2 g_t(u) (the AWGN correction), from v alone."""
    return bridge_extrapolation(u, t, v) + t * sigma**2 * bridge_score(u, t, v)


# ----------------------------------------------------------------------------- integrators


def integrate(velocity: Velocity, u0: np.ndarray, t_end: float, steps: int, method: str = "heun") -> np.ndarray:
    """Integrate du/dt = v_t(u) from t=0 to ``t_end`` on a uniform grid."""
    u = u0.copy()
    ts = np.linspace(0.0, t_end, steps + 1)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        h = t1 - t0
        k1 = velocity(u, t0)
        if method == "euler":
            u = u + h * k1
        elif method == "heun":
            u = u + 0.5 * h * (k1 + velocity(u + h * k1, t1))
        elif method == "rk4":
            tm = t0 + 0.5 * h
            k2 = velocity(u + 0.5 * h * k1, tm)
            k3 = velocity(u + 0.5 * h * k2, tm)
            k4 = velocity(u + h * k3, t1)
            u = u + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            raise ValueError(f"unknown method {method!r}")
    return u


# ----------------------------------------------------------------------------- metrics


def sliced_w2(a: np.ndarray, b: np.ndarray, n_dirs: int = 32, n: int = 8192) -> float:
    """Empirical sliced W2 over ``n_dirs`` equally spaced directions (as in Appendix D.3)."""
    n = min(n, len(a), len(b))
    angles = np.pi * np.arange(n_dirs) / n_dirs
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=0)
    pa = np.sort(a[:n] @ dirs, axis=0)
    pb = np.sort(b[:n] @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def w2_exact(a: np.ndarray, b: np.ndarray, n: int = 2048) -> float:
    """Full 2-D W2 between the first ``n`` samples of each set (optimal assignment)."""
    n = min(n, len(a), len(b))
    cost = cdist(a[:n], b[:n], "sqeuclidean")
    rows, cols = linear_sum_assignment(cost)
    return float(np.sqrt(cost[rows, cols].mean()))


def off_mode_mass(mix: RingMixture, samples: np.ndarray, radius_in_tau: float = 3.0) -> float:
    """Fraction of samples farther than ``radius_in_tau * tau`` from every center."""
    d = cdist(samples, mix.centers).min(axis=1)
    return float((d > radius_in_tau * mix.tau).mean())


def d_center(mix: RingMixture, samples: np.ndarray) -> float:
    """E min_k |U - mu_k|^2: concentration near centers (low) vs displacement (high)."""
    return float((cdist(samples, mix.centers, "sqeuclidean").min(axis=1)).mean())


def nearest_center_tv(mix: RingMixture, samples: np.ndarray) -> float:
    """TV distance between the nearest-center label histogram and uniform."""
    labels = cdist(samples, mix.centers).argmin(axis=1)
    freq = np.bincount(labels, minlength=mix.k) / len(samples)
    return float(0.5 * np.abs(freq - 1.0 / mix.k).sum())


def cov_trace_ratio(mix: RingMixture, samples: np.ndarray) -> float:
    return float(samples.var(axis=0).sum() / mix.cov_trace)


def summarize(mix: RingMixture, samples: np.ndarray, target: np.ndarray, n_ot: int = 2048) -> dict[str, float]:
    """The metric bundle used throughout; ``target`` is an independent clean sample."""
    return {
        "cov_ratio": cov_trace_ratio(mix, samples),
        "off_mode": off_mode_mass(mix, samples),
        "d_center": d_center(mix, samples),
        "nc_tv": nearest_center_tv(mix, samples),
        "sliced_w2": sliced_w2(samples, target),
        "w2": w2_exact(samples, target, n_ot),
    }
