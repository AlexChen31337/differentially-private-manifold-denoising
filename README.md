# Differentially Private Manifold Denoising

Implementation of **Algorithm 2 (DP-ManifoldDenoiser)** and **Algorithm 1 (DP-Projector)** from:

> Wu, J., Sun, Y., & Yao, Z. (2026). *Differentially Private Manifold Denoising*. arXiv:2604.00942.

## Overview

This package provides a differentially private framework for denoising query points using a sensitive reference dataset, without compromising the privacy of the reference data.

**Core idea:** Given a private reference dataset `{y_i}` lying near a `d`-dimensional manifold `M` in `R^D`, and noisy public query points `{z^(q)}`, iteratively project the queries toward `M` using only privately-released local geometry summaries.

### Algorithm

At each iteration `t` for query `x^(q,t)`:

1. **Kernel weights** `alpha_i(x)` assign soft responsibilities to nearby reference points using a compactly-supported kernel of bandwidth `h`.
2. **Weighted tangent projector** `P_hat^w = sum_i alpha_i * P_{y_i}` aggregates precomputed local PCA projectors.
3. **DP-Projector** (Algorithm 1): add symmetric Gaussian noise `W ~ N(0, zeta_P^2 I)` to `P_hat^w`, re-extract top-`d` eigenvectors to restore rank-`d` structure (post-processing invariance).
4. **Private mean** `b_tilde = b_bar + xi_m`, where `xi_m ~ N(0, zeta_m^2 I)`.
5. **Update**: `x^(q,t+1) = x^(q,t) - (I - P_tilde^w)(x^(q,t) - b_tilde)` — subtract the estimated normal component.

### Privacy Accounting

Privacy uses **zCDP composition** (Bun & Steinke, 2016):
- Total zCDP budget `rho_tot` is derived from `(epsilon, delta)` via `epsilon = rho + 2*sqrt(rho * ln(1/delta))`.
- Budget is split uniformly across `m` queries: `rho^(q) = rho_tot / m`.
- Per query, each of `T` iterations uses fraction `theta` for the projector and `(1-theta)` for the mean.
- Noise scales: `zeta = sensitivity / sqrt(2 * rho)` (Gaussian mechanism under zCDP).

### Sensitivity bounds (from Lemma 2)

| Summary | Frobenius/L2 sensitivity |
|---|---|
| Weighted projector `P_hat^w` | `C / (n * h^d)` |
| Weighted mean `b_bar` | `C / (n * h^(d-1))` |

## Installation

```bash
pip install -e ".[dev]"
# or with uv:
uv pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from src import DPManifoldDenoiser

# Generate noisy circle data (reference)
rng = np.random.default_rng(0)
theta = rng.uniform(0, 2 * np.pi, 1000)
X_clean = np.stack([np.cos(theta), np.sin(theta)], axis=1)
X = X_clean + rng.standard_normal(X_clean.shape) * 0.1  # private reference

# Noisy query points
theta_q = rng.uniform(0, 2 * np.pi, 50)
Q_clean = np.stack([np.cos(theta_q), np.sin(theta_q)], axis=1)
Q = Q_clean + rng.standard_normal(Q_clean.shape) * 0.3  # public queries

# Denoise with (epsilon=1, delta=1e-5)-DP
denoiser = DPManifoldDenoiser(
    epsilon=1.0,
    delta=1e-5,
    bandwidth=0.5,       # h: neighborhood radius
    n_components=1,      # d: intrinsic dimension of the circle
    n_iterations=5,      # T: denoising iterations
    theta=0.5,           # budget split: 50% projector, 50% mean
    random_state=42,
)

Q_denoised = denoiser.fit_denoise(X, Q)

# Check improvement
dist_before = np.abs(np.linalg.norm(Q, axis=1) - 1.0).mean()
dist_after  = np.abs(np.linalg.norm(Q_denoised, axis=1) - 1.0).mean()
print(f"Mean dist to circle -- before: {dist_before:.4f}, after: {dist_after:.4f}")

# Inspect privacy guarantee
eps, delta = denoiser.privacy_loss()
print(f"Privacy guarantee: ({eps:.4f}, {delta})-DP")
```

## API

### `DPManifoldDenoiser`

| Parameter | Default | Description |
|---|---|---|
| `epsilon` | `1.0` | Privacy budget ε > 0 |
| `delta` | `1e-5` | Privacy failure probability δ ∈ (0,1) |
| `bandwidth` | `0.5` | Kernel bandwidth h (local neighborhood radius) |
| `n_components` | `2` | Intrinsic dimension d of the manifold |
| `n_iterations` | `5` | Number of denoising iterations T |
| `theta` | `0.5` | Fraction of zCDP budget for projector mechanism ∈ [0,1] |
| `beta` | `2` | Kernel exponent β ≥ 2 |
| `random_state` | `None` | Random seed |

**Methods:**
- `fit(X)` — precompute local PCA projectors on private reference dataset `X`.
- `denoise(Q)` — denoise query points `Q` using privately estimated geometry.
- `fit_denoise(X, Q)` — convenience: fit then denoise.
- `privacy_loss()` — return `(epsilon, delta)` privacy guarantee.

### `src.utils`

Standalone utility functions:
- `knn_indices(X, query, k)` — k-nearest neighbor indices.
- `ball_indices(X, query, h)` — indices of points within ball of radius h.
- `kernel_weights(X, query, h, beta)` — compactly-supported normalized kernel weights.
- `local_sensitivity(neighborhood)` — L2 sensitivity of the mean query.
- `gaussian_mechanism_sigma(sensitivity, epsilon, delta)` — standard Gaussian mechanism noise scale.
- `zcdp_to_approx_dp(rho, delta)` — zCDP to (ε,δ)-DP conversion.
- `approx_dp_to_zcdp(epsilon, delta)` — (ε,δ)-DP to zCDP conversion.
- `project_onto_subspace(point, basis, center)` — affine subspace projection.
- `dp_projector(projector, sensitivity, epsilon, delta, n_components, rng)` — Algorithm 1 standalone.
- `validate_privacy_params(epsilon, delta)` — validate DP parameters.

## Tests

```bash
uv run pytest tests/ -v --cov=src --cov-report=term-missing
```

## Citation

```bibtex
@article{wu2026dpmanifold,
  title   = {Differentially Private Manifold Denoising},
  author  = {Wu, Jiaqi and Sun, Yiqing and Yao, Zhigang},
  journal = {arXiv preprint arXiv:2604.00942},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.00942}
}
```

## License

MIT. See [LICENSE](LICENSE).
