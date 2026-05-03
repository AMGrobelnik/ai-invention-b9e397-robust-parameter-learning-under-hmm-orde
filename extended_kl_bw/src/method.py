#!/usr/bin/env python3
"""
Extended KL-BW with Bias-Variance Characterization and Ablation.

Runs 315 configurations (5 seeds × 3 k_true × 3 d × 7 T) with three methods:
  BW        – standard Baum-Welch (5 restarts, 100 iterations each)
  BW-warm   – BW best restart + 80 extra unconstrained iterations
  KL-BW     – BW best restart + 80 KL-constrained iterations (epsilon=0.01)

True model: k-th order HMM with N_true = d^k_true augmented states.
Fitted model: always d states (misspecified when k_true > 1).
"""

import gc
import json
import math
import multiprocessing
import resource
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from numba import njit
from scipy.optimize import brentq, curve_fit, linear_sum_assignment
from scipy.stats import iqr

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger.remove()
GREEN, CYAN, END = "\033[92m", "\033[96m", "\033[0m"
FMT = f"{GREEN}{{time:HH:mm:ss}}{END}|{{level:<7}}|{CYAN}{{function}}{END}| {{message}}"
logger.add(sys.stdout, level="INFO", format=FMT)
WORKSPACE = Path(__file__).parent
(WORKSPACE / "logs").mkdir(exist_ok=True)
logger.add(WORKSPACE / "logs/run.log", rotation="30 MB", level="DEBUG")

# ---------------------------------------------------------------------------
# Hardware / memory limits  (30 GB total, cap at 20 GB for safety)
# ---------------------------------------------------------------------------
_RAM_BUDGET = 20 * 1024**3
resource.setrlimit(resource.RLIMIT_AS, (_RAM_BUDGET * 3, _RAM_BUDGET * 3))

# ---------------------------------------------------------------------------
# Experiment hyper-parameters
# ---------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
K_TRUES = [1, 2, 3]
DS = [4, 8, 16]
TS = [50, 100, 250, 500, 1000, 2000, 5000]
D_OBS = 10           # observation dimensionality
N_RESTARTS = 3       # random restarts for BW
BW_ITER = 50         # iterations per BW restart
EXTRA_ITER = 30      # extra iterations for warm / KL-BW
EPSILON = 0.01       # KL-ball radius
SPECTRAL_THRESHOLD = 0.1
NUM_WORKERS = 8      # parallel workers (10 CPUs – 2 for main/OS)


# ===========================================================================
# HMM utilities
# ===========================================================================

# ---------------------------------------------------------------------------
# Numba-JIT forward/backward kernels (compiled on first call, ~1s warm-up)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _forward_numba(B: np.ndarray, A: np.ndarray, pi: np.ndarray,
                   alpha: np.ndarray, c: np.ndarray) -> None:
    """Rabiner-scaled forward pass, in-place. All arrays pre-allocated."""
    T, n = B.shape
    s = 0.0
    for j in range(n):
        alpha[0, j] = pi[j] * B[0, j]
        s += alpha[0, j]
    if s < 1e-300:
        s = 1e-300
    c[0] = s
    for j in range(n):
        alpha[0, j] /= s
    for t in range(1, T):
        s = 0.0
        for j in range(n):
            v = 0.0
            for i in range(n):
                v += alpha[t - 1, i] * A[i, j]
            v *= B[t, j]
            alpha[t, j] = v
            s += v
        if s < 1e-300:
            s = 1e-300
        c[t] = s
        for j in range(n):
            alpha[t, j] /= s


@njit(cache=True)
def _backward_numba(B: np.ndarray, A: np.ndarray, c: np.ndarray,
                    beta: np.ndarray) -> None:
    """Rabiner-scaled backward pass, in-place."""
    T, n = B.shape
    for j in range(n):
        beta[T - 1, j] = 1.0
    for t in range(T - 2, -1, -1):
        scale = c[t + 1]
        for i in range(n):
            v = 0.0
            for j in range(n):
                v += A[i, j] * B[t + 1, j] * beta[t + 1, j]
            beta[t, i] = v / scale


# ---------------------------------------------------------------------------

def _logsumexp(a: np.ndarray) -> float:
    m = float(a.max())
    return m + math.log(float(np.exp(a - m).sum()))


def log_emission_prob(O: np.ndarray, mu: np.ndarray, log_sigma: np.ndarray) -> np.ndarray:
    """Log P(O[t] | state=j) for all t,j – fully vectorised.

    Args:
        O: (T, d_obs)
        mu: (n_states, d_obs)
        log_sigma: (n_states, d_obs)
    Returns:
        log_B: (T, n_states)
    """
    sigma = np.exp(log_sigma)               # (n_states, d_obs)
    diff = O[:, None, :] - mu[None, :, :]  # (T, n_states, d_obs)
    log_p = (
        -0.5 * np.log(2 * np.pi)
        - log_sigma[None, :, :]
        - 0.5 * (diff / sigma[None, :, :]) ** 2
    )
    return log_p.sum(axis=2)  # (T, n_states)


def forward_backward(log_B: np.ndarray, A: np.ndarray, pi: np.ndarray):
    """E-step with Rabiner scaled probabilities (numerically stable and correct).

    Uses the standard Rabiner (1989) scaling:
      - alpha[t] divided by c[t] = sum_j alpha_unscaled[t,j]
      - beta[t] divided by c[t+1] (same scale factors → gamma = alpha*beta sums to 1)
      - xi[t,i,j] = alpha[t,i]*A[i,j]*B[t+1,j]*beta[t+1,j] sums to c[t+1] per t
        → normalize per t (divide by c[t+1] = xi[t].sum()) → xi_true

    Args:
        log_B: (T, n) log emission probabilities
        A:     (n, n) transition matrix (row-stochastic, probabilities)
        pi:    (n,)   initial distribution (probabilities)
    Returns:
        gamma:   (T, n)        state occupation  (rows sum to 1)
        xi:      (T-1, n, n)   transition occupation  (per-t rows sum to 1)
        log_lik: scalar
    """
    T, n = log_B.shape
    # Per-row max shift for numerical safety
    shifts = log_B.max(axis=1)              # (T,)
    B = np.ascontiguousarray(np.exp(log_B - shifts[:, None]))  # (T, n), all ≤ 1
    A_c = np.ascontiguousarray(A)

    # ---- Forward (Rabiner scaling) via numba kernel ----
    alpha = np.empty((T, n))
    c = np.empty(T)
    _forward_numba(B, A_c, pi, alpha, c)

    # ---- Backward (Rabiner: divide by same c[t+1]) via numba kernel ----
    beta = np.empty((T, n))
    _backward_numba(B, A_c, c, beta)

    # ---- Gamma: alpha[t] * beta[t] sums to 1 per t by construction ----
    gamma = alpha * beta
    # Safety clip (tiny floating-point negatives)
    gamma = np.clip(gamma, 0.0, None)
    gamma_sum = gamma.sum(axis=1, keepdims=True).clip(1e-300)
    gamma /= gamma_sum

    # ---- Xi: xi[t] sums to c[t+1]; divide by xi[t].sum() → xi_true[t] ----
    # xi_true[t,i,j] = P(q_t=i, q_{t+1}=j | O)
    ab = B[1:] * beta[1:]                                        # (T-1, n)
    xi = alpha[:-1, :, None] * A[None, :, :] * ab[:, None, :]   # (T-1, n, n)
    xi_sum = xi.sum(axis=(1, 2), keepdims=True).clip(1e-300)
    xi /= xi_sum   # each xi[t] now sums to 1

    # ---- Log-likelihood ----
    log_lik = float(np.log(c).sum() + shifts.sum())

    return gamma, xi, log_lik


def m_step_transitions(gamma: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Unconstrained M-step for transition matrix."""
    A_num = xi.sum(axis=0)              # (n, n)
    A_new = A_num / A_num.sum(axis=1, keepdims=True).clip(1e-300)
    # avoid zeros
    A_new = np.where(A_new < 1e-300, 1e-300, A_new)
    A_new /= A_new.sum(axis=1, keepdims=True)
    return A_new


def m_step_emissions(O: np.ndarray, gamma: np.ndarray):
    """M-step for diagonal Gaussian emissions.

    Returns updated mu (n, d_obs) and log_sigma (n, d_obs).
    """
    denom = gamma.sum(axis=0)[:, None].clip(1e-300)   # (n, 1)
    mu_new = (gamma.T @ O) / denom                    # (n, d_obs)
    diff = O[:, None, :] - mu_new[None, :, :]         # (T, n, d_obs)
    var = (gamma[:, :, None] * diff ** 2).sum(axis=0) / denom  # (n, d_obs)
    log_sigma_new = 0.5 * np.log(var.clip(1e-8))
    return mu_new, log_sigma_new


def m_step_pi(gamma: np.ndarray) -> np.ndarray:
    pi = gamma[0]
    pi = np.where(pi < 1e-300, 1e-300, pi)
    return pi / pi.sum()


# ---------------------------------------------------------------------------
# KL-ball projection for transition rows
# ---------------------------------------------------------------------------

def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) where p, q are probability vectors."""
    mask = p > 1e-300
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask].clip(1e-300)))))


def _kl_projected_row(a_new: np.ndarray, a_old: np.ndarray, epsilon: float
                      ) -> tuple[np.ndarray, bool]:
    """Project row a_new onto KL(· || a_old) ≤ epsilon ball.

    Uses geometric interpolation: a*(lam)(i) ∝ a_new(i) · a_old(i)^lam
    Binary-search for lam≥0 so that KL(a*(lam) || a_old) = epsilon.

    Returns (projected_row, was_active).
    """
    if kl_div(a_new, a_old) <= epsilon:
        return a_new, False

    def kl_at_lam(lam: float) -> float:
        unnorm = a_new * (a_old ** lam)
        unnorm = np.where(unnorm < 1e-300, 1e-300, unnorm)
        proj = unnorm / unnorm.sum()
        return kl_div(proj, a_old) - epsilon

    try:
        lam_star = brentq(kl_at_lam, 0.0, 200.0, xtol=1e-8, maxiter=200)
    except ValueError:
        # bracket failure – use lam=200 (almost a_old)
        lam_star = 200.0
        logger.debug("KL projection bracket failure, using lam=200")

    unnorm = a_new * (a_old ** lam_star)
    unnorm = np.where(unnorm < 1e-300, 1e-300, unnorm)
    proj = unnorm / unnorm.sum()
    return proj, True


def kl_constrained_m_step(gamma: np.ndarray, xi: np.ndarray,
                           A_old: np.ndarray, epsilon: float
                           ) -> tuple[np.ndarray, float]:
    """KL-constrained M-step for transitions.

    Returns (A_new, constraint_activation_rate).
    """
    A_unc = m_step_transitions(gamma, xi)
    n = A_unc.shape[0]
    A_new = np.empty_like(A_unc)
    activations = 0
    for j in range(n):
        row, active = _kl_projected_row(A_unc[j], A_old[j], epsilon)
        A_new[j] = row
        if active:
            activations += 1
    return A_new, activations / n


# ---------------------------------------------------------------------------
# Viterbi decode
# ---------------------------------------------------------------------------

def viterbi_decode(log_B: np.ndarray, log_A: np.ndarray, log_pi: np.ndarray
                   ) -> np.ndarray:
    """Viterbi algorithm in log space. Returns state sequence (T,)."""
    T, n = log_B.shape
    delta = np.empty((T, n))
    psi = np.zeros((T, n), dtype=int)
    delta[0] = log_pi + log_B[0]
    for t in range(1, T):
        trans = delta[t - 1][:, None] + log_A  # (n, n)
        psi[t] = trans.argmax(axis=0)
        delta[t] = trans.max(axis=0) + log_B[t]
    path = np.empty(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def viterbi_accuracy(O: np.ndarray, A: np.ndarray, mu: np.ndarray,
                     log_sigma: np.ndarray, pi: np.ndarray,
                     Q_true_base: np.ndarray) -> float:
    """Decode with fitted model, compute accuracy via Hungarian matching."""
    log_B = log_emission_prob(O, mu, log_sigma)
    log_A = np.log(np.clip(A, 1e-300, None))
    log_pi = np.log(np.clip(pi, 1e-300, None))
    Q_fit = viterbi_decode(log_B, log_A, log_pi)
    n = A.shape[0]
    # Build confusion matrix via bincount (vectorized)
    flat = Q_fit * n + Q_true_base.astype(int)
    conf = np.bincount(flat, minlength=n * n).reshape(n, n)
    row_ind, col_ind = linear_sum_assignment(-conf)
    # Apply mapping via lookup array
    mapping_arr = np.arange(n)
    mapping_arr[row_ind] = col_ind
    Q_mapped = mapping_arr[Q_fit]
    return float(np.mean(Q_mapped == Q_true_base.astype(int)))


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def _init_params(n_states: int, d_obs: int, rng: np.random.Generator
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random initialisation: A (n,n), mu (n,d_obs), log_sigma (n,d_obs), pi (n,)."""
    A = rng.dirichlet(np.ones(n_states), size=n_states)
    mu = rng.standard_normal((n_states, d_obs))
    log_sigma = rng.uniform(-0.5, 0.5, (n_states, d_obs))
    pi = rng.dirichlet(np.ones(n_states))
    return A, mu, log_sigma, pi


# ---------------------------------------------------------------------------
# Core BW runner
# ---------------------------------------------------------------------------

def _run_bw_single(O: np.ndarray, n_states: int, n_iter: int,
                   init: tuple | None, rng: np.random.Generator
                   ) -> dict:
    """One run of Baum-Welch from given (or random) init. Returns best params + LL."""
    if init is None:
        A, mu, log_sigma, pi = _init_params(n_states, O.shape[1], rng)
    else:
        A, mu, log_sigma, pi = (x.copy() for x in init)

    prev_ll = -np.inf

    for _ in range(n_iter):
        log_B = log_emission_prob(O, mu, log_sigma)
        gamma, xi, log_lik = forward_backward(log_B, A, pi)
        if not np.isfinite(log_lik):
            break
        A = m_step_transitions(gamma, xi)
        mu, log_sigma = m_step_emissions(O, gamma)
        pi = m_step_pi(gamma)
        prev_ll = log_lik

    return {"A": A, "mu": mu, "log_sigma": log_sigma, "pi": pi, "log_lik": prev_ll}


def run_bw(O: np.ndarray, n_states: int, n_iter: int, n_restarts: int,
           rng: np.random.Generator) -> dict:
    """BW with multiple restarts; return best by log-likelihood."""
    best = None
    for _ in range(n_restarts):
        res = _run_bw_single(O, n_states, n_iter, None, rng)
        if best is None or res["log_lik"] > best["log_lik"]:
            best = res
    return best  # type: ignore[return-value]


def run_bw_warm(O: np.ndarray, n_states: int, n_restarts: int,
                extra_iter: int, rng: np.random.Generator) -> dict:
    """BW: find best restart with BW_ITER, then run extra_iter more unconstrained."""
    best = run_bw(O, n_states, BW_ITER, n_restarts, rng)
    init = (best["A"], best["mu"], best["log_sigma"], best["pi"])
    res = _run_bw_single(O, n_states, extra_iter, init, rng)
    return res


def run_kl_bw(O: np.ndarray, n_states: int, epsilon: float,
              n_restarts: int, extra_iter: int,
              rng: np.random.Generator) -> dict:
    """KL-BW: find best restart, then run extra_iter KL-constrained iterations."""
    best = run_bw(O, n_states, BW_ITER, n_restarts, rng)
    A = best["A"].copy()
    mu = best["mu"].copy()
    log_sigma = best["log_sigma"].copy()
    pi = best["pi"].copy()
    total_activation = 0.0
    valid_steps = 0
    final_ll = best["log_lik"]

    for _ in range(extra_iter):
        log_B = log_emission_prob(O, mu, log_sigma)
        gamma, xi, log_lik = forward_backward(log_B, A, pi)
        if not np.isfinite(log_lik):
            break
        A_new, act_rate = kl_constrained_m_step(gamma, xi, A, epsilon)
        mu, log_sigma = m_step_emissions(O, gamma)
        pi = m_step_pi(gamma)
        A = A_new
        total_activation += act_rate
        valid_steps += 1
        final_ll = log_lik
    return {
        "A": A, "mu": mu, "log_sigma": log_sigma, "pi": pi,
        "log_lik": final_ll,
        "constraint_activation_rate": total_activation / valid_steps if valid_steps > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# True model generation
# ---------------------------------------------------------------------------

def spectral_gap(A: np.ndarray) -> float:
    """Estimate 1 - |λ_2| of row-stochastic matrix A."""
    n = A.shape[0]
    if n <= 256:
        try:
            eigvals = np.abs(np.linalg.eigvals(A))
            eigvals[::-1].sort()
            return float(1.0 - eigvals[1]) if n > 1 else 1.0
        except np.linalg.LinAlgError:
            pass
    # Large matrix: ARPACK for top-2 eigenvalues
    try:
        from scipy.sparse.linalg import eigs
        vals, _ = eigs(A.T, k=min(3, n - 1), which="LM", maxiter=500,
                       tol=1e-6)
        abs_vals = np.sort(np.abs(vals))[::-1]
        return float(1.0 - abs_vals[1]) if len(abs_vals) > 1 else 1.0
    except Exception:
        return 0.5   # assume OK if estimation fails


def generate_true_model(seed: int, k_true: int, d: int
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Generate k-th order HMM with d base states.

    True state space: N = d^k_true augmented states.
    Returns (A_true, mu_true, log_sigma_true, gap) or None if gap < threshold.
    """
    rng = np.random.default_rng((seed, k_true, d))
    N = d ** k_true
    # Sample transition matrix (Dirichlet with alpha=0.5 → sparse, diverse)
    A = rng.dirichlet(np.ones(N) * 0.5, size=N)
    gap = spectral_gap(A)
    if gap < SPECTRAL_THRESHOLD:
        return None
    mu = rng.standard_normal((N, D_OBS))
    log_sigma = rng.uniform(-0.3, 0.3, (N, D_OBS))
    return A, mu, log_sigma, gap


def simulate_hmm(A: np.ndarray, mu: np.ndarray, log_sigma: np.ndarray,
                 T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate T observations from an HMM.

    Returns (O, Q) where O is (T, d_obs) and Q is (T,) hidden states.
    """
    N = A.shape[0]
    pi = np.ones(N) / N
    Q = np.empty(T, dtype=int)
    Q[0] = rng.choice(N, p=pi)
    for t in range(1, T):
        Q[t] = rng.choice(N, p=A[Q[t - 1]])
    sigma = np.exp(log_sigma)   # (N, d_obs)
    O = rng.normal(mu[Q], sigma[Q])  # (T, d_obs)
    return O, Q


# ---------------------------------------------------------------------------
# Per-config worker
# ---------------------------------------------------------------------------

def run_config(seed: int, k_true: int, d: int) -> dict:
    """Run all T values for one (seed, k_true, d) configuration.

    Returns a result dict or {'skipped': True, 'reason': ...}.
    """
    logger.info(f"seed={seed} k_true={k_true} d={d} – generating model")
    true_model = generate_true_model(seed, k_true, d)
    if true_model is None:
        logger.warning(f"seed={seed} k_true={k_true} d={d} – spectral gap too small, skipping")
        return {"seed": seed, "k_true": k_true, "d": d, "skipped": True,
                "reason": "spectral_gap < 0.1"}

    A_true, mu_true, log_sigma_true, gap = true_model
    N_true = d ** k_true
    logger.info(f"seed={seed} k_true={k_true} d={d} – N_true={N_true} gap={gap:.3f}")

    # Simulate all sequences upfront (share random state across T values)
    sim_rng = np.random.default_rng((seed, k_true, d, 99))
    T_max = max(TS)
    O_full, Q_full = simulate_hmm(A_true, mu_true, log_sigma_true, T_max, sim_rng)

    # Map augmented states to base states (last component of k-tuple)
    Q_base_full = Q_full % d

    config_results = {}
    for T in TS:
        O = O_full[:T]
        Q_base = Q_base_full[:T]

        fit_rng = np.random.default_rng((seed, k_true, d, T))
        try:
            # Method 1: Standard BW
            res_bw = run_bw(O, d, BW_ITER, N_RESTARTS, fit_rng)
            acc_bw = viterbi_accuracy(O, res_bw["A"], res_bw["mu"],
                                      res_bw["log_sigma"], res_bw["pi"], Q_base)

            # Method 2: BW-warm (reset rng to reproduce same restarts)
            fit_rng2 = np.random.default_rng((seed, k_true, d, T))
            res_bw_warm = run_bw_warm(O, d, N_RESTARTS, EXTRA_ITER, fit_rng2)
            acc_bw_warm = viterbi_accuracy(O, res_bw_warm["A"], res_bw_warm["mu"],
                                           res_bw_warm["log_sigma"], res_bw_warm["pi"], Q_base)

            # Method 3: KL-BW
            fit_rng3 = np.random.default_rng((seed, k_true, d, T))
            res_kl = run_kl_bw(O, d, EPSILON, N_RESTARTS, EXTRA_ITER, fit_rng3)
            acc_kl = viterbi_accuracy(O, res_kl["A"], res_kl["mu"],
                                      res_kl["log_sigma"], res_kl["pi"], Q_base)
            car = res_kl["constraint_activation_rate"]

            config_results[T] = {
                "viterbi_acc_bw": acc_bw,
                "viterbi_acc_bw_warm": acc_bw_warm,
                "viterbi_acc_kl_bw": acc_kl,
                "constraint_activation_rate": car,
                "gains_pp": {
                    "BW_vs_BW_warm": 100.0 * (acc_bw_warm - acc_bw),
                    "BW_warm_vs_KL_BW": 100.0 * (acc_kl - acc_bw_warm),
                    "BW_vs_KL_BW": 100.0 * (acc_kl - acc_bw),
                },
            }
            logger.debug(
                f"seed={seed} k={k_true} d={d} T={T}: "
                f"BW={acc_bw:.3f} warm={acc_bw_warm:.3f} KL={acc_kl:.3f}"
            )
        except Exception:
            logger.error(f"seed={seed} k={k_true} d={d} T={T} – computation failed")
            config_results[T] = None

    del O_full, Q_full, Q_base_full, A_true, mu_true, log_sigma_true
    gc.collect()

    return {
        "seed": seed, "k_true": k_true, "d": d,
        "spectral_gap": gap,
        "skipped": False,
        "results_by_T": config_results,
    }


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

def bias_variance_decomposition(all_configs: list[dict]) -> dict:
    """Fit error(T) = bias + c * T^(-alpha) per (k_true, d, method)."""
    from itertools import product

    methods = ["BW", "BW_warm", "KL_BW"]
    method_keys = ["viterbi_acc_bw", "viterbi_acc_bw_warm", "viterbi_acc_kl_bw"]

    result = {}
    valid = [c for c in all_configs if not c.get("skipped") and c.get("results_by_T")]

    for k_true, d in product(K_TRUES, DS):
        for method, mkey in zip(methods, method_keys):
            # Collect error(T) across seeds
            T_vals, err_vals = [], []
            for T in TS:
                errs = []
                for cfg in valid:
                    if cfg["k_true"] == k_true and cfg["d"] == d:
                        row = cfg["results_by_T"].get(T)
                        if row and row.get(mkey) is not None:
                            errs.append(1.0 - row[mkey])
                if len(errs) >= 2:
                    T_vals.append(float(T))
                    err_vals.append(float(np.mean(errs)))

            key = f"k{k_true}_d{d}_{method}"
            if len(T_vals) < 3:
                result[key] = {"fit_success": False,
                               "reason": "insufficient_data"}
                continue

            T_arr = np.array(T_vals)
            e_arr = np.array(err_vals)

            def model_func(T, bias, c, alpha):
                return bias + c * T ** (-alpha)

            for p0 in [[0.1, 0.5, 0.5], [0.2, 0.2, 0.3], [0.05, 1.0, 0.8]]:
                try:
                    popt, _ = curve_fit(
                        model_func, T_arr, e_arr,
                        p0=p0, bounds=([0, 0, 0.01], [1, 10, 2]),
                        maxfev=2000,
                    )
                    bias, c, alpha = popt
                    e_pred = model_func(T_arr, *popt)
                    ss_res = np.sum((e_arr - e_pred) ** 2)
                    ss_tot = np.sum((e_arr - e_arr.mean()) ** 2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
                    result[key] = {
                        "bias": float(bias), "c": float(c), "alpha": float(alpha),
                        "r_squared": float(r2),
                        "fit_success": True,
                        "warn_r2": r2 < 0.75,
                        "T_vals": T_vals,
                        "mean_error": err_vals,
                    }
                    break
                except Exception:
                    continue
            else:
                # Linearised fallback: log(error - 0) ≈ log(c) - alpha*log(T)
                try:
                    log_T = np.log(T_arr)
                    log_e = np.log(np.clip(e_arr, 1e-8, None))
                    coeffs = np.polyfit(log_T, log_e, 1)
                    alpha = -coeffs[0]
                    c = math.exp(coeffs[1])
                    result[key] = {
                        "bias": 0.0, "c": float(c), "alpha": float(alpha),
                        "r_squared": None, "fit_success": True,
                        "linearized_fallback": True,
                        "T_vals": T_vals, "mean_error": err_vals,
                    }
                except Exception as e:
                    result[key] = {"fit_success": False, "reason": str(e)}

    return result


def outlier_detection(all_configs: list[dict]) -> dict:
    """Flag seeds where accuracy at T=2000 is < Q1 - 1.5*IQR."""
    from itertools import product

    outliers = {}
    valid = [c for c in all_configs if not c.get("skipped")]

    for k_true, d in product(K_TRUES, DS):
        group = [c for c in valid if c["k_true"] == k_true and c["d"] == d]
        accs = []
        for cfg in group:
            row = cfg.get("results_by_T", {}).get(2000)
            if row:
                accs.append((cfg["seed"], row.get("viterbi_acc_kl_bw", np.nan)))

        if len(accs) < 3:
            continue
        seeds, vals = zip(*accs)
        vals_arr = np.array(vals, dtype=float)
        q1 = float(np.percentile(vals_arr, 25))
        q3 = float(np.percentile(vals_arr, 75))
        iqr_val = q3 - q1
        threshold = q1 - 1.5 * iqr_val
        flagged = [int(s) for s, v in zip(seeds, vals_arr) if v < threshold]
        key = f"k{k_true}_d{d}"
        outliers[key] = {
            "flagged_seeds": flagged,
            "threshold": float(threshold),
            "q1": q1, "q3": q3, "iqr": float(iqr_val),
        }

    return outliers


def constraint_activation_analysis(all_configs: list[dict]) -> dict:
    """Aggregate constraint_activation_rate by (k_true, d, T)."""
    from itertools import product

    analysis = {}
    valid = [c for c in all_configs if not c.get("skipped")]

    for k_true, d in product(K_TRUES, DS):
        group = [c for c in valid if c["k_true"] == k_true and c["d"] == d]
        by_T = {}
        for T in TS:
            rates = []
            seed_detail = {}
            for cfg in group:
                row = cfg.get("results_by_T", {}).get(T)
                if row and row.get("constraint_activation_rate") is not None:
                    r = row["constraint_activation_rate"]
                    if r >= 0:
                        rates.append(r)
                        seed_detail[int(cfg["seed"])] = float(r)
            by_T[T] = {
                "mean": float(np.mean(rates)) if rates else None,
                "std": float(np.std(rates)) if rates else None,
                "seed_detail": seed_detail,
            }
        analysis[f"k{k_true}_d{d}"] = by_T

    return analysis


def compute_summary_gains(all_configs: list[dict]) -> dict:
    """Aggregate gain statistics overall and by k_true."""
    valid = [c for c in all_configs if not c.get("skipped")]
    all_gains = {"BW_vs_BW_warm": [], "BW_warm_vs_KL_BW": [], "BW_vs_KL_BW": []}
    by_k: dict[int, dict[str, list]] = {
        k: {"BW_vs_BW_warm": [], "BW_warm_vs_KL_BW": [], "BW_vs_KL_BW": []}
        for k in K_TRUES
    }

    for cfg in valid:
        k = cfg["k_true"]
        for T_results in cfg.get("results_by_T", {}).values():
            if T_results is None:
                continue
            g = T_results.get("gains_pp", {})
            for gk in all_gains:
                if gk in g and g[gk] is not None:
                    all_gains[gk].append(g[gk])
                    by_k[k][gk].append(g[gk])

    def _stats(vals: list) -> dict:
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        a = np.array(vals)
        return {"mean": float(a.mean()), "std": float(a.std()), "n": len(a)}

    summary: dict[str, Any] = {
        "overall": {gk: _stats(all_gains[gk]) for gk in all_gains},
        "by_k_true": {
            k: {gk: _stats(by_k[k][gk]) for gk in by_k[k]} for k in K_TRUES
        },
    }
    return summary


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def format_output(all_configs: list[dict], skipped: list[dict],
                  bv: dict, outliers: dict, ca: dict, sg: dict) -> dict:
    """Build exp_gen_sol_out.json compatible output."""
    examples = []
    for cfg in all_configs:
        if cfg.get("skipped"):
            continue
        seed, k_true, d = cfg["seed"], cfg["k_true"], cfg["d"]
        for T, T_res in cfg.get("results_by_T", {}).items():
            if T_res is None:
                continue
            input_str = f"seed={seed}, k_true={k_true}, d={d}, T={T}"
            output_str = json.dumps(T_res)
            examples.append({
                "input": input_str,
                "output": output_str,
                "predict_bw": str(round(T_res["viterbi_acc_bw"], 6)),
                "predict_bw_warm": str(round(T_res["viterbi_acc_bw_warm"], 6)),
                "predict_kl_bw": str(round(T_res["viterbi_acc_kl_bw"], 6)),
                "metadata_seed": seed,
                "metadata_k_true": k_true,
                "metadata_d": d,
                "metadata_T": T,
                "metadata_spectral_gap": cfg["spectral_gap"],
                "metadata_constraint_activation_rate":
                    T_res.get("constraint_activation_rate"),
            })

    return {
        "metadata": {
            "method_name": "KL-BW",
            "description": (
                "Extended KL-constrained Baum-Welch with bias-variance characterization. "
                "315 configs: 5 seeds × 3 k_true × 3 d × 7 T."
            ),
            "parameters": {
                "seeds": SEEDS, "k_trues": K_TRUES, "ds": DS, "Ts": TS,
                "d_obs": D_OBS, "n_restarts": N_RESTARTS,
                "bw_iter": BW_ITER, "extra_iter": EXTRA_ITER,
                "epsilon": EPSILON,
            },
            "n_examples": len(examples),
            "skipped_configs": [
                {"seed": c["seed"], "k_true": c["k_true"],
                 "d": c["d"], "reason": c["reason"]}
                for c in skipped
            ],
        },
        "datasets": [{
            "dataset": "synthetic_hmm",
            "examples": examples,
        }],
    }


def format_full_output(all_configs: list[dict], skipped: list[dict],
                       bv: dict, outliers: dict, ca: dict, sg: dict) -> dict:
    """Full analysis output (not schema-constrained)."""
    # Flatten results
    results_by_seed: dict = {}
    for cfg in all_configs:
        if cfg.get("skipped"):
            continue
        s, k, d = str(cfg["seed"]), str(cfg["k_true"]), str(cfg["d"])
        results_by_seed.setdefault(s, {}).setdefault(k, {})[d] = {
            "spectral_gap": cfg["spectral_gap"],
            "results_by_T": {
                str(T): v for T, v in cfg["results_by_T"].items()
            },
        }
    return {
        "experiment_config": {
            "seeds": SEEDS, "k_trues": K_TRUES, "ds": DS, "Ts": TS,
            "d_obs": D_OBS, "n_restarts": N_RESTARTS, "bw_iter": BW_ITER,
            "extra_iter": EXTRA_ITER, "epsilon": EPSILON,
        },
        "results_by_seed": results_by_seed,
        "bias_variance_decomposition": bv,
        "constraint_activation_analysis": ca,
        "outlier_analysis": outliers,
        "summary_gains": sg,
        "skipped_configs": [
            {"seed": c["seed"], "k_true": c["k_true"],
             "d": c["d"], "reason": c["reason"]}
            for c in skipped
        ],
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_results(all_configs: list[dict]) -> None:
    """Assert correctness of result values."""
    for cfg in all_configs:
        if cfg.get("skipped"):
            continue
        for T, res in cfg.get("results_by_T", {}).items():
            if res is None:
                continue
            for key in ["viterbi_acc_bw", "viterbi_acc_bw_warm", "viterbi_acc_kl_bw"]:
                v = res[key]
                assert 0.0 <= v <= 1.0, f"{key}={v} out of [0,1] at config {cfg}"
            car = res["constraint_activation_rate"]
            if car >= 0:
                assert 0.0 <= car <= 1.0, f"constraint_rate={car} out of [0,1]"
            for gk, gv in res["gains_pp"].items():
                assert isinstance(gv, float), f"gain {gk}={gv} not float"
    logger.info("Validation passed: all accuracies in [0,1], rates in [0,1]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _prewarm_numba() -> None:
    """Compile numba kernels before forking workers (cache=True also writes disk cache)."""
    n, T = 4, 10
    _B = np.ones((T, n)) / n
    _A = np.eye(n) * 0.9 + 0.1 / n
    _pi = np.ones(n) / n
    _alpha = np.empty((T, n))
    _c = np.empty(T)
    _beta = np.empty((T, n))
    _forward_numba(_B, _A, _pi, _alpha, _c)
    _backward_numba(_B, _A, _c, _beta)
    logger.info("Numba JIT pre-warmed")


@logger.catch
def main() -> None:
    logger.info("=" * 60)
    logger.info("KL-BW Experiment starting")
    logger.info(f"Configs: {len(SEEDS)*len(K_TRUES)*len(DS)} combos × {len(TS)} T values")
    logger.info(f"Workers: {NUM_WORKERS}")
    logger.info("=" * 60)

    _prewarm_numba()   # compile JIT kernels before forking workers

    # Build job list
    jobs = [
        (seed, k_true, d)
        for seed in SEEDS
        for k_true in K_TRUES
        for d in DS
    ]

    all_configs: list[dict] = []
    skipped: list[dict] = []

    # Use ThreadPoolExecutor: avoids fork/spawn issues with numba JIT,
    # numpy and numba both release the GIL so threads run in parallel.
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futures = {pool.submit(run_config, s, k, d): (s, k, d) for s, k, d in jobs}
        done = 0
        for fut in as_completed(futures):
            s, k, d = futures[fut]
            done += 1
            try:
                res = fut.result()
                if res.get("skipped"):
                    skipped.append(res)
                else:
                    all_configs.append(res)
                logger.info(
                    f"[{done}/{len(jobs)}] seed={s} k={k} d={d} done "
                    f"({'skipped' if res.get('skipped') else 'OK'})"
                )
            except Exception:
                logger.error(f"seed={s} k={k} d={d} – worker raised exception")
                skipped.append({"seed": s, "k_true": k, "d": d,
                                 "skipped": True, "reason": "exception"})

    logger.info(f"Completed {len(all_configs)} configs, skipped {len(skipped)}")

    # Validation
    validate_results(all_configs)

    # Post-processing
    logger.info("Running bias-variance decomposition …")
    bv = bias_variance_decomposition(all_configs)

    logger.info("Running outlier detection …")
    outliers = outlier_detection(all_configs)

    logger.info("Running constraint activation analysis …")
    ca = constraint_activation_analysis(all_configs)

    logger.info("Computing summary gains …")
    sg = compute_summary_gains(all_configs)

    # Format outputs
    logger.info("Writing outputs …")
    method_out = format_output(all_configs, skipped, bv, outliers, ca, sg)
    full_out = format_full_output(all_configs, skipped, bv, outliers, ca, sg)

    out_path = WORKSPACE / "method_out.json"
    full_path = WORKSPACE / "full_method_out.json"

    class _NpEncoder(json.JSONEncoder):
        def default(self, o: Any) -> Any:
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.bool_):
                return bool(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    out_path.write_text(json.dumps(method_out, indent=2, cls=_NpEncoder))
    full_path.write_text(json.dumps(full_out, indent=2, cls=_NpEncoder))

    logger.info(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    logger.info(f"Wrote {full_path} ({full_path.stat().st_size / 1e6:.1f} MB)")

    # Print summary
    sg_overall = sg.get("overall", {})
    for gk, stats in sg_overall.items():
        if stats["mean"] is not None:
            logger.info(f"  {gk}: mean={stats['mean']:.2f} pp  (n={stats['n']})")

    logger.info("Done.")


if __name__ == "__main__":
    main()
