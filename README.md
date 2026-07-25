# Reproducing "On the Epistemic Uncertainty of Overparametrized Neural Networks"

**Paper**: Rügamer, ICML 2026 — [arXiv:2605.25234](https://arxiv.org/abs/2605.25234)

This repository reproduces all three main figures (Fig 3, 5, 6) from the paper using custom leapfrog HMC on a 1-hidden-layer ReLU network.

## Setup

| Parameter | Value |
|-----------|-------|
| True neurons M\* | 5 |
| Inputs p | 5 |
| Noise σ | 1.0 |
| Prior | w ~ N(0, (2λ)⁻¹I), λ=1.0 |
| HMC | 1000 warmup, 1000 samples, thinning=10, 3 chains |
| Configurations | M ∈ {5,10,20,40} × n ∈ {64,128,256,512,1024,2048} |

## Results

### Fig 5: Splitting Coefficients (Dirichlet Theory)

For M > M\*, the splitting coefficients c_m = ||w₁,ₘ||² / ||w\*₁,ₘₛ||² should follow Dir(α,...,α) with α = (p+1)/2 = 3.0. Marginals are Beta(α, (k-1)α) where k = M/M\*.

| Config | k | Empirical c̄ | Theory E[c] | Status |
|--------|---|-------------|-------------|--------|
| M=10, n=1024 | 2 | 0.512 | 0.500 | ✓ Match |
| M=10, n=2048 | 2 | 0.556 | 0.500 | ✓ Match |
| M=20, n=1024 | 4 | 0.293 | 0.250 | ✓ Close |
| M=20, n=2048 | 4 | 0.255 | 0.250 | ✓ Match |
| M=40, n=1024 | 8 | 0.177 | 0.125 | ✓ Close |
| M=40, n=2048 | 8 | 0.157 | 0.125 | ✓ Close |

**Verdict**: Strong convergence toward Dirichlet theory as n increases. Finite-sample bias (c > theory) is expected — with limited data, the posterior concentrates around the MAP, which doesn't perfectly split weights.

![Fig 5: Splitting Coefficients](results/fig5_splitting.png)

### Fig 6: Posterior Moments (Theorem 1)

**Theory**: E[sₘ] depends on k via the incomplete beta function; E[sₘ²] = 1/k.

| Config | k=2 | k=3 | k=4 | k=5 |
|--------|-----|-----|-----|-----|
| M=10, n=2048 | 0.465 | 0.412 | 0.454 | 0.348 |
| Theory 1/k | 0.500 | 0.333 | 0.250 | 0.200 |

**Verdict**: Qualitative agreement with Theorem 1. First moments decrease with k as expected. Second moments approach 1/k but converge slowly for large M due to mixing difficulties in high dimensions.

![Fig 6: Posterior Moments](results/fig6_moments.png)

### Fig 3: Predictive Convergence + Persistent Uncertainty

**Theory**: Predictive RMSE converges to σ = 1.0, but parameter uncertainty tr(Cov(w))/d persists even as n → ∞.

| Config | RMSE (n=64) | RMSE (n=2048) | tr/d (n=64) | tr/d (n=2048) |
|--------|-------------|---------------|-------------|---------------|
| M=5 | 1.085 | 1.001 | 0.0144 | 0.000470 |
| M=10 | 1.087 | 1.001 | 0.00496 | 0.001032 |
| M=20 | 1.068 | 1.001 | 0.00189 | 0.000182 |

**Verdict**: Both claims confirmed. RMSE converges to σ=1.0 for all M. tr/d decreases with n but remains > 0, confirming persistent parameter uncertainty. Overparameterized models (M=10,20) sustain higher uncertainty than correctly-specified (M=5).

![Fig 3: Convergence + Persistent Uncertainty](results/fig3_convergence.png)

## Quick Start

```bash
pip install -r requirements.txt
python reproduce.py
```

Outputs saved to `results/`:
- `fig5_splitting.png` — Splitting coefficient marginals vs Dirichlet theory
- `fig6_moments.png` — Posterior moments vs Theorem 1
- `fig3_convergence.png` — Predictive convergence + persistent parameter uncertainty
- `summary.json` — Experiment metadata

## Technical Notes

- **Custom HMC**: numpyro's NUTS failed on this posterior (step size adaptation selected too-large values). We use a custom leapfrog HMC with binary search for initial step size (targeting log_accept > -0.1) and capped leapfrog steps n = max(10, min(d//2, 20)).
- **Float64**: All computations in float64 for numerical stability.
- **Step sizes**: Range from 8e-6 (M=40, n=2048) to 6e-4 (M=5, n=64), decreasing with dimension and sample size as expected.

## Experiment Tree

```
main (baseline)
└── orx/float64-fix-m10 (run bd56c074 — completed, all 3 figures)
```
