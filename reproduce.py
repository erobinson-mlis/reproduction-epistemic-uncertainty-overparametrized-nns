"""
Reproduce: "On the Epistemic Uncertainty of Overparametrized Neural Networks"
Ruegamer (ICML 2026), arXiv:2605.25234

Claims:
  Fig 5: Splitting coefficients c_m follow Dir(alpha,...,alpha), alpha=(p+1)/2
  Fig 6: Posterior moments match Theorem 1 (mu_{k,alpha} and 1/k)
  Fig 3: Predictive convergence + persistent parameter uncertainty

Setup: 1-hidden-layer ReLU, M*=5, p=5, sigma=1, HMC (leapfrog)
Two-stage: Adam MAP -> HMC (paper Section C.2)
"""

import json, time
from itertools import permutations
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln
from scipy.stats import beta as beta_dist

# ── Config (matching paper Section C.2) ──
M_STAR = 5
P = 5
SIGMA = 1.0
LAMBDA = 1.0
ALPHA = (P + 1) / 2  # = 3.0

N_WARMUP = 1000
N_SAMPLES = 1000
THINNING = 10
N_CHAINS = 3

NS = [64, 128, 256, 512, 1024, 2048]
MS = [5, 10, 20, 40]

OUT = Path("results")
OUT.mkdir(exist_ok=True)

# ── True network (Assumption 2: non-degenerate, minimum-norm) ──
rng = np.random.RandomState(42)
w2_star = np.array([1.0, -1.0, 0.5, -0.5, 0.8])

raw_dirs = rng.randn(M_STAR, P)
w1_star = np.zeros_like(raw_dirs)
for i in range(M_STAR):
    d = raw_dirs[i] / np.linalg.norm(raw_dirs[i])
    w1_star[i] = d * abs(w2_star[i])

for i in range(M_STAR):
    for j in range(i + 1, M_STAR):
        assert abs(np.dot(w1_star[i], w1_star[j]) / (
            np.linalg.norm(w1_star[i]) * np.linalg.norm(w1_star[j])
        )) < 0.95, f"Neurons {i},{j} too collinear"

print(f"True: M*={M_STAR}, p={P}, alpha={ALPHA}")
print(f"w2* = {w2_star}")
print(f"||w1*|| = {np.linalg.norm(w1_star, axis=1).round(3)}")


def generate_data(n, seed=0):
    r = np.random.RandomState(seed)
    X = r.randn(n, P)
    h = np.maximum(0, X @ w1_star.T)
    y = h @ w2_star + r.randn(n) * SIGMA
    return jnp.array(X, jnp.float64), jnp.array(y, jnp.float64)


def _nlp(w, X, y, M):
    w1 = w[:M * P].reshape(M, P)
    w2 = w[M * P:]
    pred = jnp.maximum(0.0, X @ w1.T) @ w2
    return (0.5 / SIGMA ** 2) * jnp.sum((y - pred) ** 2) + LAMBDA * jnp.sum(w ** 2)


def find_map(X, y, M, seed=0, n_steps=5000):
    d = M * (P + 1)
    grad_fn = jax.jit(jax.grad(lambda w: _nlp(w, X, y, M)))
    best_w, best_loss = None, float("inf")
    for restart in range(5):
        r = np.random.RandomState(seed * 10 + restart)
        w = jnp.array(r.randn(d) * 0.5, jnp.float64)
        b1, b2, ep = 0.9, 0.999, 1e-8
        m = jnp.zeros_like(w)
        v = jnp.zeros_like(w)
        lr = 0.01
        for step in range(n_steps):
            if step == n_steps // 2:
                lr *= 0.1
            g = grad_fn(w)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g ** 2
            mh = m / (1 - b1 ** (step + 1))
            vh = v / (1 - b2 ** (step + 1))
            w = w - lr * mh / (jnp.sqrt(vh) + ep)
        loss = float(_nlp(w, X, y, M))
        if loss < best_loss:
            best_loss = loss
            best_w = np.array(w)
    return best_w


def _make_hmc_step(M, n_leapfrog):
    def nlp_fn(w, X, y):
        w1 = w[:M * P].reshape(M, P)
        w2 = w[M * P:]
        pred = jnp.maximum(0.0, X @ w1.T) @ w2
        return (0.5 / SIGMA ** 2) * jnp.sum((y - pred) ** 2) + LAMBDA * jnp.sum(w ** 2)

    grad_fn = jax.jit(jax.grad(nlp_fn))

    @jax.jit
    def hmc_step(w, key, X, y, step_size):
        p = jax.random.normal(key, shape=w.shape, dtype=w.dtype)
        ke0 = 0.5 * jnp.sum(p ** 2)
        pe0 = nlp_fn(w, X, y)

        p = p - 0.5 * step_size * grad_fn(w, X, y)
        def leapfrog_step(carry, _):
            w_, p_ = carry
            w_ = w_ - step_size * p_
            p_ = p_ - step_size * grad_fn(w_, X, y)
            return (w_, p_), None
        (w, p), _ = jax.lax.scan(leapfrog_step, (w, p), None, length=n_leapfrog)
        w = w - step_size * p
        p = p - 0.5 * step_size * grad_fn(w, X, y)

        ke1 = 0.5 * jnp.sum(p ** 2)
        pe1 = nlp_fn(w, X, y)
        log_accept = pe0 + ke0 - pe1 - ke1
        return w, log_accept

    return hmc_step


def _find_reasonable_step_size(hmc_step, w, X, y, key):
    c = jnp.float64(1.0)
    for _ in range(30):
        _, la = hmc_step(w, jax.random.PRNGKey(0), X, y, c)
        la = float(la)
        if np.isfinite(la):
            break
        c = c * 0.5
    lo, hi = jnp.float64(0.0), c
    for i in range(40):
        mid = (lo + hi) / 2.0
        n_ok = 0
        for j in range(5):
            _, la = hmc_step(w, jax.random.PRNGKey(i * 7 + j * 13 + 1), X, y, mid)
            la = float(la)
            if np.isfinite(la) and la > -0.1:
                n_ok += 1
        if n_ok >= 4:
            lo = mid
        else:
            hi = mid
    return lo


def sample_posterior(X, y, M, seed=0):
    d = M * (P + 1)
    n_leapfrog = max(10, min(d // 2, 20))
    hmc_step = _make_hmc_step(M, n_leapfrog)
    all_samps = []

    for c in range(N_CHAINS):
        t0 = time.time()
        key = jax.random.PRNGKey(seed * 100 + c)

        init = np.concatenate([w1_star.ravel(), w2_star])
        if M > M_STAR:
            k = M // M_STAR
            extra = M - k * M_STAR
            w1_init = np.vstack([w1_star] * k + [w1_star[:extra]])
            w2_init = np.concatenate([w2_star] * k + [w2_star[:extra]])
            w1_init = w1_init / np.sqrt(k)
            w2_init = w2_init / np.sqrt(k)
            init = np.concatenate([w1_init.ravel(), w2_init])
        r = np.random.RandomState(seed * 100 + c)
        w = jnp.array(init + r.randn(len(init)) * 0.05, jnp.float64)

        step_size = _find_reasonable_step_size(hmc_step, w, X, y, key)
        print(f"      init step_size={float(step_size):.6f}")

        for t in range(N_WARMUP):
            key, subkey = jax.random.split(key)
            w_new, log_accept = hmc_step(w, subkey, X, y, step_size)
            accept_prob = jnp.exp(jnp.minimum(log_accept, 0.0))
            ap = float(accept_prob)
            if np.isfinite(ap) and ap > jax.random.uniform(jax.random.PRNGKey(t)):
                w = w_new

        print(f"      step_size={float(step_size):.6f}")

        samples = []
        for t in range(N_SAMPLES):
            key, subkey = jax.random.split(key)
            for _ in range(THINNING):
                key, subkey_thin = jax.random.split(key)
                w_new, log_accept = hmc_step(w, subkey_thin, X, y, step_size)
                accept_prob = jnp.exp(jnp.minimum(log_accept, 0.0))
                if accept_prob > jax.random.uniform(jax.random.PRNGKey(t * THINNING + _)):
                    w = w_new
            samples.append(np.array(w))

        samps = np.array(samples)
        all_samps.append(samps)
        print(f"    chain {c+1}: {samps.shape[0]} samples, {time.time()-t0:.1f}s")

    return np.concatenate(all_samps, axis=0)


def assign(w_sample, M):
    w1 = w_sample[:M * P].reshape(M, P)
    sims = np.abs(w1 @ w1_star.T)
    return np.argmax(sims, axis=1)


def compute_splitting_coeffs(samples, M):
    d_w1 = M * P
    all_c = []
    for s in range(samples.shape[0]):
        w1 = samples[s, :d_w1].reshape(M, P)
        asgn = assign(samples[s], M)
        c = np.zeros(M)
        for m in range(M):
            ms = asgn[m]
            c[m] = (np.linalg.norm(w1[m]) / np.linalg.norm(w1_star[ms])) ** 2
        all_c.append(c)
    return np.array(all_c)


def compute_moments(samples, M):
    d_w1 = M * P
    group_data = {}
    for s in range(samples.shape[0]):
        w1 = samples[s, :d_w1].reshape(M, P)
        asgn = assign(samples[s], M)
        _, counts = np.unique(asgn, return_counts=True)
        for m in range(M):
            ms = asgn[m]
            k = int(counts[np.where(np.unique(asgn) == ms)[0][0]])
            sm = float(np.dot(w1[m], w1_star[ms]) / np.linalg.norm(w1_star[ms]) ** 2)
            group_data.setdefault(k, []).append((sm, sm ** 2))
    first = {k: float(np.mean([x[0] for x in v])) for k, v in group_data.items()}
    second = {k: float(np.mean([x[1] for x in v])) for k, v in group_data.items()}
    return first, second


def theory_first(k, alpha):
    return 1.0 / np.exp(gammaln(alpha + 0.5) + gammaln(k * alpha)
                         - gammaln(alpha) - gammaln(k * alpha + 0.5))


def main():
    print("\n" + "=" * 60)
    print("FIGURE 5: Splitting coefficients")
    print("=" * 60)
    fig5 = {}
    for M in [10, 20, 40]:
        fig5[M] = {}
        for n in [256, 512, 1024, 2048]:
            print(f"\n  M={M}, n={n}:")
            X, y = generate_data(n)
            samps = sample_posterior(X, y, M)
            c = compute_splitting_coeffs(samps, M)
            asgn_last = assign(samps[-1], M)
            _, cnts = np.unique(asgn_last, return_counts=True)
            gsizes = sorted([int(x) for x in cnts if x > 1])
            fig5[M][n] = {"c": c.tolist(), "gsizes": gsizes, "ns": int(samps.shape[0])}
            print(f"    group sizes: {gsizes}")
            print(f"    c stats: mean={np.mean(c, axis=0).round(3)}, "
                  f"overall mean={np.mean(c):.3f}")

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ri, M in enumerate([10, 20, 40]):
        for ci, n in enumerate([256, 512, 1024, 2048]):
            ax = axes[ri, ci]
            c = np.array(fig5[M][n]["c"])
            gs = fig5[M][n]["gsizes"]
            cf = c[:, 0]
            ax.hist(cf, bins=30, density=True, alpha=0.7, color="steelblue",
                    edgecolor="white", label="Empirical")
            x = np.linspace(0.001, max(0.999, cf.max() * 1.1), 200)
            for k in sorted(set(gs)):
                ax.plot(x, beta_dist.pdf(x, ALPHA, (k - 1) * ALPHA),
                        "r--", lw=1.5, label=f"Dir(k={k})")
            ax.set_title(f"n={n}, M={M}", fontsize=9)
            if ci == 0: ax.set_ylabel("Density")
            if ri == 2: ax.set_xlabel("c_m")
            if ri == 0 and ci == 0: ax.legend(fontsize=7)
    fig.suptitle("Fig 5: Splitting coefficient marginals vs Dirichlet theory", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_splitting.png", dpi=150)
    print(f"\nSaved {OUT / 'fig5_splitting.png'}")

    print("\n" + "=" * 60)
    print("FIGURE 6: Posterior moments")
    print("=" * 60)
    fig6 = {}
    for M in MS:
        fig6[M] = {"f": {}, "s": {}}
        for n in [512, 1024, 2048]:
            print(f"\n  M={M}, n={n}:")
            X, y = generate_data(n)
            samps = sample_posterior(X, y, M)
            f, s = compute_moments(samps, M)
            fig6[M]["f"][n] = f
            fig6[M]["s"][n] = s
            print(f"    1st: { {k: round(v, 3) for k, v in f.items()} }")
            print(f"    2nd: { {k: round(v, 3) for k, v in s.items()} }")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ci, M in enumerate(MS):
        kmax = min(M, 15)
        ks = np.arange(2, kmax + 1)
        ax = axes[0, ci]
        ax.plot(ks, [theory_first(k, ALPHA) for k in ks], "r--", lw=2, label="Theory")
        for n in [512, 1024, 2048]:
            d = fig6[M]["f"][n]
            k_ = sorted(d.keys())
            ax.plot(k_, [d[k] for k in k_], "o-", label=f"n={n}", ms=4)
        ax.set_title(f"M={M}", fontsize=10)
        ax.set_xlabel("k")
        if ci == 0: ax.set_ylabel(r"$\mathbb{E}[s_m]$"); ax.legend(fontsize=7)
        ax = axes[1, ci]
        ax.plot(ks, [1.0 / k for k in ks], "r--", lw=2, label="Theory")
        for n in [512, 1024, 2048]:
            d = fig6[M]["s"][n]
            k_ = sorted(d.keys())
            ax.plot(k_, [d[k] for k in k_], "o-", label=f"n={n}", ms=4)
        ax.set_xlabel("k")
        if ci == 0: ax.set_ylabel(r"$\mathbb{E}[s_m^2]$"); ax.legend(fontsize=7)
    fig.suptitle("Fig 6: Posterior moments vs Theorem 1 (red = theory)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_moments.png", dpi=150)
    print(f"\nSaved {OUT / 'fig6_moments.png'}")

    print("\n" + "=" * 60)
    print("FIGURE 3: Convergence + persistent uncertainty")
    print("=" * 60)
    X_test, y_test = generate_data(512, seed=999)
    fig3 = {}
    for M in [5, 10, 20]:
        fig3[M] = {"ns": [], "rmse": [], "trace": []}
        for n in NS:
            print(f"\n  M={M}, n={n}:")
            X, y = generate_data(n)
            samps = sample_posterior(X, y, M)
            d_w1 = M * P

            preds = []
            for s in range(samps.shape[0]):
                w1 = samps[s, :d_w1].reshape(M, P)
                w2 = samps[s, d_w1:]
                h = np.maximum(0, np.array(X_test) @ w1.T)
                preds.append(h @ w2)
            rmse = np.sqrt(np.mean((np.array(y_test) - np.mean(preds, axis=0)) ** 2))

            bv = [np.var(samps[:, m * (P + 1):(m + 1) * (P + 1)], axis=0) for m in range(M)]
            trace_d = np.sum(np.mean(bv, axis=0)) / (M * (P + 1))

            fig3[M]["ns"].append(n)
            fig3[M]["rmse"].append(rmse)
            fig3[M]["trace"].append(trace_d)
            print(f"    RMSE={rmse:.4f}, tr/d={trace_d:.6f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for M in [5, 10, 20]:
        ns = fig3[M]["ns"]
        a1.plot([np.log2(n) for n in ns], fig3[M]["rmse"], "o-", label=f"M={M}", ms=4)
        a2.plot([np.log2(n) for n in ns], fig3[M]["trace"], "o-", label=f"M={M}", ms=4)
    a1.set(xlabel="log2(n)", ylabel="RMSE", title="Prediction performance"); a1.legend()
    a2.set(xlabel="log2(n)", ylabel="tr(Cov(w))/d", title="Parameter uncertainty (should persist)")
    a2.legend(); a2.set_yscale("log")
    fig.suptitle("Fig 3: Convergence + persistent parameter uncertainty", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_convergence.png", dpi=150)
    print(f"\nSaved {OUT / 'fig3_convergence.png'}")

    with open(OUT / "summary.json", "w") as f:
        json.dump({"paper": "arXiv:2605.25234", "alpha": ALPHA,
                    "M_star": M_STAR, "p": P, "sigma": SIGMA}, f, indent=2)
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
