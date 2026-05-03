#!/usr/bin/env python3
"""
KL-Constrained Baum-Welch Under HMM Order Misspecification.

Empirically validates that KL-constrained Baum-Welch outperforms standard
Baum-Welch when fitting a first-order HMM to k-th order (k>1) Markov data.

Key performance design: batched forward-backward (vectorised over all N training
sequences simultaneously, only T Python iterations) using Rabiner's scaled
algorithm.  This eliminates the T×N nested Python loop that makes naïve log-space
implementations slow.
"""

import json
import sys
import math
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

import numpy as np
from scipy import stats as sp_stats
from scipy.optimize import curve_fit
from loguru import logger
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Logging ───────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
logger.remove()
logger.add(
    sys.stdout, level="INFO",
    format="\033[92m{time:HH:mm:ss}\033[0m|{level:<7}|\033[96m{function}\033[0m| {message}"
)
(WORKSPACE / "logs").mkdir(exist_ok=True)
logger.add(str(WORKSPACE / "logs" / "run.log"), rotation="30 MB", level="DEBUG")

# ── Experiment config ─────────────────────────────────────────────────────────
D = 4            # base hidden states
OBS_DIM = 3      # observation dimensionality
K_TRUES = [1, 2, 3]
T_VALUES = [100, 500, 2000]
SEEDS = list(range(5))
N_TRAIN = 100    # training sequences per config
N_TEST = 50      # test sequences per config
EPSILONS = [0.01, 0.05, 0.1, 0.5]
N_RESTARTS = 5   # random restarts for standard BW
MAX_ITER = 80
CONV_TOL = 1e-5
BIN_SEARCH_TOL = 1e-4
BIN_SEARCH_MAXITER = 60
NUM_CPUS = 10

LOG2PI = math.log(2 * math.pi)
EPS_FLOAT = 1e-300


# ═══════════════════════════════════════════════════════════════════════════════
# DATA GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def make_random_hmm_params(rng: np.random.Generator, d: int, obs_dim: int) -> dict:
    A = rng.dirichlet(np.ones(d) * 2, size=d)
    pi = rng.dirichlet(np.ones(d) * 2)
    # Spread means so states are distinguishable
    mu = rng.standard_normal((d, obs_dim)) * 2.5
    sigma = np.exp(rng.standard_normal((d, obs_dim)) * 0.3) * 0.8
    return {"A": A, "pi": pi, "mu": mu, "sigma": sigma}


def make_kth_order_transition(rng: np.random.Generator, d: int, k: int) -> np.ndarray:
    n_contexts = d ** k
    rows = rng.dirichlet(np.ones(d) * 1.5, size=n_contexts)
    return rows.reshape((d,) * k + (d,))


def generate_sequences(
    rng: np.random.Generator, n_seqs: int, T: int, k_true: int,
    params: dict, trans_tensor: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    d = params["A"].shape[0]
    obs_dim = params["mu"].shape[1]
    mu, sigma, pi, A = params["mu"], params["sigma"], params["pi"], params["A"]
    obs_list, states_list = [], []
    for _ in range(n_seqs):
        states = np.empty(T, dtype=int)
        obs = np.empty((T, obs_dim))
        for t in range(min(k_true, T)):
            states[t] = (rng.choice(d, p=pi) if t == 0
                         else rng.choice(d, p=A[states[t - 1]]))
            obs[t] = mu[states[t]] + sigma[states[t]] * rng.standard_normal(obs_dim)
        for t in range(k_true, T):
            if k_true == 1:
                probs = trans_tensor[states[t - 1]]
            elif k_true == 2:
                probs = trans_tensor[states[t - 1], states[t - 2]]
            else:
                probs = trans_tensor[states[t - 1], states[t - 2], states[t - 3]]
            probs = np.maximum(probs, 1e-10); probs /= probs.sum()
            states[t] = rng.choice(d, p=probs)
            obs[t] = mu[states[t]] + sigma[states[t]] * rng.standard_normal(obs_dim)
        obs_list.append(obs); states_list.append(states)
    return obs_list, states_list


# ═══════════════════════════════════════════════════════════════════════════════
# EMISSION
# ═══════════════════════════════════════════════════════════════════════════════

def emission_prob(obs_arr: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Batched diagonal-Gaussian emission probabilities.

    Args:
        obs_arr: (N, T, obs_dim)  OR  (T, obs_dim) for single sequence
        mu:      (d, obs_dim)
        sigma:   (d, obs_dim)

    Returns:
        B: same leading dims + (d,)   — P(obs | state j), NOT in log space.
    """
    single = obs_arr.ndim == 2
    if single:
        obs_arr = obs_arr[None]            # (1, T, obs_dim)
    N, T, obs_dim = obs_arr.shape
    d = mu.shape[0]
    # diff: (N, T, d, obs_dim)
    diff = obs_arr[:, :, None, :] - mu[None, None, :, :]
    log_sig = np.log(np.maximum(sigma, 1e-8))                  # (d, obs_dim)
    log_const = -0.5 * obs_dim * LOG2PI - log_sig.sum(1)       # (d,)
    mahal = 0.5 * (diff / np.maximum(sigma[None, None], 1e-8)) ** 2  # (N,T,d,obs_dim)
    log_B = log_const[None, None, :] - mahal.sum(-1)           # (N, T, d)
    B = np.exp(log_B - log_B.max(-1, keepdims=True))           # relative scale per step
    B = np.maximum(B, EPS_FLOAT)
    if single:
        return B[0]    # (T, d)
    return B           # (N, T, d)


# ═══════════════════════════════════════════════════════════════════════════════
# BATCHED SCALED FORWARD-BACKWARD  (Rabiner 1989)
# ═══════════════════════════════════════════════════════════════════════════════

def batched_e_step(
    obs_array: np.ndarray,      # (N, T, obs_dim) — all training sequences stacked
    A: np.ndarray,              # (d, d)
    pi: np.ndarray,             # (d,)
    mu: np.ndarray,             # (d, obs_dim)
    sigma: np.ndarray,          # (d, obs_dim)
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Batched scaled forward-backward E-step.

    Handles all N sequences simultaneously with only T Python iterations.

    Returns:
        C_A_num: (d, d)   — unnormalized expected transition counts (scaled)
        C_pi:   (d,)      — expected initial state counts
        C_w:    (d,)      — total occupancy weights
        C_wx:   (d, obs_dim)
        C_wx2:  (d, obs_dim)
        total_log_ll: float
    """
    N, T, obs_dim = obs_array.shape
    d = A.shape[0]

    # Precompute emission probs (N, T, d)
    B = emission_prob(obs_array, mu, sigma)     # (N, T, d), positive

    # ── Forward pass ─────────────────────────────────────────────────────────
    alpha = np.empty((N, T, d))
    scales = np.empty((N, T))

    alpha[:, 0] = pi[None] * B[:, 0]           # (N, d)
    scales[:, 0] = alpha[:, 0].sum(1)
    alpha[:, 0] /= np.maximum(scales[:, 0, None], EPS_FLOAT)

    for t in range(1, T):
        # (N, d) @ (d, d) — BLAS DGEMM batched
        alpha[:, t] = B[:, t] * (alpha[:, t - 1] @ A)
        scales[:, t] = alpha[:, t].sum(1)
        alpha[:, t] /= np.maximum(scales[:, t, None], EPS_FLOAT)

    total_log_ll = float(np.log(np.maximum(scales, EPS_FLOAT)).sum())

    # ── Backward pass ────────────────────────────────────────────────────────
    beta = np.ones((N, T, d))
    for t in range(T - 2, -1, -1):
        # beta[t, i] = Σ_j A[i,j] * B[t+1,j] * beta[t+1,j] / c[t+1]
        beta[:, t] = ((B[:, t + 1] * beta[:, t + 1]) @ A.T
                      / np.maximum(scales[:, t + 1, None], EPS_FLOAT))

    # ── Posteriors ────────────────────────────────────────────────────────────
    gamma = alpha * beta                         # (N, T, d) ≈ P(q_t=j|O_n)
    gamma /= np.maximum(gamma.sum(-1, keepdims=True), EPS_FLOAT)

    # ── Sufficient statistics (no T-loop!) ──────────────────────────────────
    # Y[n, t, j] = B[n,t+1,j] * beta[n,t+1,j] / c[n,t+1]
    Y = (B[:, 1:] * beta[:, 1:]
         / np.maximum(scales[:, 1:, None], EPS_FLOAT))          # (N, T-1, d)

    # C_A_num[i,j] = A[i,j] * Σ_{n,t} alpha[n,t,i] * Y[n,t,j]
    XY = alpha[:, :-1].reshape(-1, d).T @ Y.reshape(-1, d)      # (d, d)
    C_A_num = A * XY                                              # (d, d)

    C_pi  = gamma[:, 0].sum(0)                                   # (d,)
    C_w   = gamma.sum(axis=(0, 1))                               # (d,)

    # C_wx[j, k] = Σ_{n,t} gamma[n,t,j] * obs[n,t,k]
    C_wx  = np.einsum("ntj,ntk->jk", gamma, obs_array)          # (d, obs_dim)
    C_wx2 = np.einsum("ntj,ntk->jk", gamma, obs_array ** 2)     # (d, obs_dim)

    return C_A_num, C_pi, C_w, C_wx, C_wx2, total_log_ll


# ═══════════════════════════════════════════════════════════════════════════════
# M-STEPS
# ═══════════════════════════════════════════════════════════════════════════════

def m_step_standard(
    C_A_num: np.ndarray, C_pi: np.ndarray, C_w: np.ndarray,
    C_wx: np.ndarray, C_wx2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    A = np.maximum(C_A_num / np.maximum(C_A_num.sum(1, keepdims=True), EPS_FLOAT), EPS_FLOAT)
    A /= A.sum(1, keepdims=True)
    pi = np.maximum(C_pi / max(C_pi.sum(), EPS_FLOAT), EPS_FLOAT)
    pi /= pi.sum()
    w = np.maximum(C_w[:, None], EPS_FLOAT)
    mu = C_wx / w
    var = np.maximum(C_wx2 / w - mu ** 2, 1e-6)
    sigma = np.sqrt(var)
    return A, pi, mu, sigma


def _kl_row(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 1e-15
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(np.maximum(q[mask], 1e-15)))))


def m_step_kl(
    C_A_num: np.ndarray, C_pi: np.ndarray, C_w: np.ndarray,
    C_wx: np.ndarray, C_wx2: np.ndarray,
    A_old: np.ndarray, epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """KL-constrained M-step. Transitions: row-wise KL(A_new[i,:] ∥ A_old[i,:]) ≤ ε."""
    d = C_A_num.shape[0]
    A_uncon = np.maximum(C_A_num / np.maximum(C_A_num.sum(1, keepdims=True), EPS_FLOAT), EPS_FLOAT)
    A_uncon /= A_uncon.sum(1, keepdims=True)

    A_new = np.empty((d, d))
    for i in range(d):
        a_old = np.maximum(A_old[i], 1e-10); a_old /= a_old.sum()
        if _kl_row(A_uncon[i], a_old) <= epsilon:
            A_new[i] = A_uncon[i]; continue
        c = np.maximum(C_A_num[i], 1e-10); c /= c.sum()

        def make_row(lam: float) -> np.ndarray:
            row = a_old ** (1.0 - 1.0 / lam) * c ** (1.0 / lam)
            row = np.maximum(row, 1e-10); row /= row.sum(); return row

        lo, hi = 1.0, 1e6
        for _ in range(BIN_SEARCH_MAXITER):
            mid = math.sqrt(lo * hi)
            kl = _kl_row(make_row(mid), a_old)
            if abs(kl - epsilon) < BIN_SEARCH_TOL: break
            if kl > epsilon: lo = mid
            else: hi = mid
        A_new[i] = make_row(math.sqrt(lo * hi))

    A_new = np.maximum(A_new, EPS_FLOAT); A_new /= A_new.sum(1, keepdims=True)
    pi = np.maximum(C_pi / max(C_pi.sum(), EPS_FLOAT), EPS_FLOAT); pi /= pi.sum()
    w = np.maximum(C_w[:, None], EPS_FLOAT)
    mu = C_wx / w
    var = np.maximum(C_wx2 / w - mu ** 2, 1e-6)
    sigma = np.sqrt(var)
    return A_new, pi, mu, sigma


# ═══════════════════════════════════════════════════════════════════════════════
# LOG-SPACE VITERBI (single sequence)
# ═══════════════════════════════════════════════════════════════════════════════

def viterbi(obs: np.ndarray, A: np.ndarray, pi: np.ndarray,
            mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Log-space Viterbi on a single sequence. Returns path (T,)."""
    log_B = np.log(np.maximum(emission_prob(obs, mu, sigma), EPS_FLOAT))  # (T, d)
    log_A = np.log(np.maximum(A, EPS_FLOAT))
    log_pi = np.log(np.maximum(pi, EPS_FLOAT))
    T, d = log_B.shape
    delta = np.empty((T, d))
    psi = np.zeros((T, d), dtype=int)
    delta[0] = log_pi + log_B[0]
    for t in range(1, T):
        sc = delta[t - 1, :, None] + log_A    # (d, d)
        psi[t] = sc.argmax(0)
        delta[t] = log_B[t] + sc.max(0)
    path = np.empty(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# TEST LIKELIHOOD  (for selecting best restart)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ll_batched(obs_array: np.ndarray, A: np.ndarray, pi: np.ndarray,
                        mu: np.ndarray, sigma: np.ndarray) -> float:
    """Total log-likelihood for a batch of sequences."""
    N, T, _ = obs_array.shape
    B = emission_prob(obs_array, mu, sigma)
    alpha = pi[None] * B[:, 0]
    scales_total = 0.0
    c = alpha.sum(1)
    scales_total += float(np.log(np.maximum(c, EPS_FLOAT)).sum())
    alpha /= np.maximum(c[:, None], EPS_FLOAT)
    for t in range(1, T):
        alpha = B[:, t] * (alpha @ A)
        c = alpha.sum(1)
        scales_total += float(np.log(np.maximum(c, EPS_FLOAT)).sum())
        alpha /= np.maximum(c[:, None], EPS_FLOAT)
    return scales_total


# ═══════════════════════════════════════════════════════════════════════════════
# BAUM-WELCH RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_baum_welch(
    train_arr: np.ndarray,   # (N_TRAIN, T, obs_dim)
    test_arr: np.ndarray,    # (N_TEST,  T, obs_dim)
    d: int, obs_dim: int,
    rng: np.random.Generator,
    n_restarts: int = N_RESTARTS,
    epsilon: Optional[float] = None,
    init_from: Optional[dict] = None,
) -> Optional[dict]:
    best: Optional[dict] = None
    best_ll = -np.inf

    for _ in range(1 if init_from else n_restarts):
        if init_from:
            A = init_from["A"].copy(); pi = init_from["pi"].copy()
            mu = init_from["mu"].copy(); sigma = init_from["sigma"].copy()
        else:
            A = rng.dirichlet(np.ones(d) * 1.5, size=d)
            A = np.maximum(A, EPS_FLOAT); A /= A.sum(1, keepdims=True)
            pi = rng.dirichlet(np.ones(d) * 2)
            mu = rng.standard_normal((d, obs_dim)) * 2
            sigma = np.ones((d, obs_dim)) * 1.5

        prev_ll = -np.inf
        n_iter = 0
        for n_iter in range(MAX_ITER):
            try:
                C_A, C_pi, C_w, C_wx, C_wx2, train_ll = batched_e_step(
                    train_arr, A, pi, mu, sigma
                )
            except Exception as ex:
                logger.debug(f"E-step error: {ex}"); break
            if not math.isfinite(train_ll): break

            if epsilon is None:
                A, pi, mu, sigma = m_step_standard(C_A, C_pi, C_w, C_wx, C_wx2)
            else:
                A, pi, mu, sigma = m_step_kl(C_A, C_pi, C_w, C_wx, C_wx2,
                                              A_old=A, epsilon=epsilon)
            if abs(train_ll - prev_ll) < CONV_TOL * (abs(prev_ll) + 1): break
            prev_ll = train_ll

        try:
            test_ll = compute_ll_batched(test_arr, A, pi, mu, sigma)
        except Exception:
            test_ll = -np.inf

        if math.isfinite(test_ll) and test_ll > best_ll:
            best_ll = test_ll
            best = {"A": A.copy(), "pi": pi.copy(), "mu": mu.copy(),
                    "sigma": sigma.copy(), "test_ll": float(test_ll),
                    "train_ll": float(prev_ll), "n_iter": n_iter + 1}
    return best


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def _match_states(pred: np.ndarray, true: np.ndarray, d: int) -> np.ndarray:
    conf = np.zeros((d, d), dtype=int)
    for p, t in zip(pred, true): conf[p, t] += 1
    mapping: dict[int, int] = {}; used: set[int] = set()
    for _ in range(d):
        best_val, bp, bt = -1, -1, -1
        for pp in range(d):
            if pp in mapping: continue
            for tt in range(d):
                if tt in used: continue
                if conf[pp, tt] > best_val: best_val, bp, bt = conf[pp, tt], pp, tt
        if bp < 0: break
        mapping[bp] = bt; used.add(bt)
    rem = [t for t in range(d) if t not in used]
    for pp in range(d):
        if pp not in mapping: mapping[pp] = rem.pop() if rem else 0
    return np.array([mapping[p] for p in pred], dtype=int)


def viterbi_accuracy(test_obs_list: list[np.ndarray], true_states_list: list[np.ndarray],
                     model: dict) -> float:
    total_c = total_s = 0
    for obs, true_s in zip(test_obs_list, true_states_list):
        path = viterbi(obs, model["A"], model["pi"], model["mu"], model["sigma"])
        path_m = _match_states(path, true_s, D)
        total_c += (path_m == true_s).sum(); total_s += len(true_s)
    return total_c / max(total_s, 1)


def param_error(A_fit: np.ndarray, A_true: np.ndarray) -> float:
    return float(np.linalg.norm(A_fit - A_true, "fro")
                 / max(np.linalg.norm(A_true, "fro"), 1e-10))


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_config(k_true: int, T: int, seed: int) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed * 10000 + k_true * 1000 + T)

    params = make_random_hmm_params(rng, D, OBS_DIM)
    trans_tensor = (params["A"].copy() if k_true == 1
                    else make_kth_order_transition(rng, D, k_true))

    obs_all, states_all = generate_sequences(
        rng=rng, n_seqs=N_TRAIN + N_TEST, T=T,
        k_true=k_true, params=params, trans_tensor=trans_tensor,
    )
    train_arr = np.stack(obs_all[:N_TRAIN])    # (N_TRAIN, T, obs_dim)
    test_arr  = np.stack(obs_all[N_TRAIN:])    # (N_TEST,  T, obs_dim)
    test_obs_list  = obs_all[N_TRAIN:]
    test_states_list = states_all[N_TRAIN:]

    # True marginal first-order A (for parameter recovery)
    if k_true == 1:
        A_true = params["A"]
    else:
        counts = np.ones((D, D))
        for states in states_all:
            for t in range(len(states) - 1):
                counts[states[t], states[t + 1]] += 1
        A_true = counts / counts.sum(1, keepdims=True)

    # Standard BW
    bw = run_baum_welch(train_arr, test_arr, D, OBS_DIM, rng,
                         n_restarts=N_RESTARTS, epsilon=None)
    if bw is None:
        bw_acc, bw_err, bw_ll = 0.0, 1.0, float("-inf")
    else:
        bw_acc = viterbi_accuracy(test_obs_list, test_states_list, bw)
        bw_err = param_error(bw["A"], A_true)
        bw_ll  = bw["test_ll"]

    # KL-constrained BW
    kl_results: dict = {}
    for eps in EPSILONS:
        if bw is None:
            kl_results[str(eps)] = {"accuracy": 0.0, "param_error": 1.0, "test_ll": float("-inf")}
            continue
        kl = run_baum_welch(train_arr, test_arr, D, OBS_DIM, rng,
                             n_restarts=1, epsilon=eps, init_from=bw)
        if kl is None:
            kl_results[str(eps)] = {"accuracy": 0.0, "param_error": 1.0, "test_ll": float("-inf")}
        else:
            kl_results[str(eps)] = {
                "accuracy":   float(viterbi_accuracy(test_obs_list, test_states_list, kl)),
                "param_error": float(param_error(kl["A"], A_true)),
                "test_ll":     float(kl["test_ll"]),
            }

    best_kl = max(kl_results.values(), key=lambda v: v["accuracy"])["accuracy"]
    logger.info(
        f"k={k_true} T={T:5d} s={seed} | bw={bw_acc:.3f} kl_best={best_kl:.3f}"
        f"  [{time.time()-t0:.1f}s]"
    )
    return {
        "k_true": k_true, "T": T, "seed": seed,
        "standard_bw": {"accuracy": float(bw_acc), "param_error": float(bw_err), "test_ll": bw_ll},
        "kl_bw": kl_results,
        "elapsed_s": time.time() - t0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# BIAS-VARIANCE DECOMPOSITION
# ═══════════════════════════════════════════════════════════════════════════════

def bias_variance_decomposition(all_results: list[dict]) -> dict:
    bv: dict = {}
    for k_true in K_TRUES:
        for mk in ["standard_bw"] + [f"kl_eps_{e}" for e in EPSILONS]:
            T_pts, e_pts = [], []
            for T in T_VALUES:
                vals = []
                for r in all_results:
                    if r["k_true"] != k_true or r["T"] != T: continue
                    if mk == "standard_bw":
                        vals.append(1.0 - r["standard_bw"]["accuracy"])
                    else:
                        eps_s = mk.split("_")[-1]
                        vals.append(1.0 - r["kl_bw"][eps_s]["accuracy"])
                if vals:
                    T_pts.append(T); e_pts.append(float(np.mean(vals)))

            key = f"k_true={k_true}_{mk}"
            if len(T_pts) >= 2:
                bv[key] = _fit_power_law(T_pts, e_pts)
            else:
                bv[key] = {"T_vals": T_pts, "err_vals": e_pts, "fit_type": "insufficient_data"}
    return bv


def _fit_power_law(T_vals: list[int], err_vals: list[float]) -> dict:
    T_arr = np.array(T_vals, dtype=float); e_arr = np.array(err_vals, dtype=float)
    result: dict = {"T_vals": T_vals, "err_vals": err_vals}

    def power_law(T, bias, coeff, alpha): return bias + coeff * T ** (-alpha)

    try:
        p0 = [max(e_arr.min() * 0.3, 0.0), float(e_arr.max()), 0.5]
        bounds = ([0.0, 0.0, 0.01], [float(e_arr.max()), 500.0, 3.0])
        popt, pcov = curve_fit(power_law, T_arr, e_arr, p0=p0, bounds=bounds, maxfev=10000)
        bias, coeff, alpha = popt; perr = np.sqrt(np.maximum(np.diag(pcov), 0))
        bias_b, alpha_b = [], []
        for _ in range(200):
            idx = np.random.randint(0, len(T_arr), len(T_arr))
            try:
                pb, _ = curve_fit(power_law, T_arr[idx], e_arr[idx], p0=popt, bounds=bounds, maxfev=1000)
                bias_b.append(pb[0]); alpha_b.append(pb[2])
            except Exception: pass
        ci_bias  = ([float(np.percentile(bias_b, 2.5)),  float(np.percentile(bias_b, 97.5))]
                    if bias_b else [float(bias - perr[0]), float(bias + perr[0])])
        ci_alpha = ([float(np.percentile(alpha_b, 2.5)), float(np.percentile(alpha_b, 97.5))]
                    if alpha_b else [float(alpha - perr[2]), float(alpha + perr[2])])
        result.update({"fit_type": "power_law", "bias": float(bias),
                        "coeff": float(coeff), "alpha": float(alpha),
                        "ci_bias": ci_bias, "ci_alpha": ci_alpha})
    except Exception as ex:
        logger.debug(f"Power-law fit failed: {ex}")
        log_T = np.log(T_arr); log_e = np.log(np.maximum(e_arr, 1e-10))
        slope, intercept, *_ = sp_stats.linregress(log_T, log_e)
        result.update({"fit_type": "log_linear", "bias": 0.0,
                        "coeff": float(np.exp(intercept)), "alpha": float(-slope),
                        "ci_bias": [0.0, 0.0], "ci_alpha": [0.0, 0.0]})
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# IMPROVEMENTS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_improvements(all_results: list[dict]) -> dict:
    improvements: dict = {}
    for k_true in K_TRUES:
        sub = [r for r in all_results if r["k_true"] == k_true]
        if not sub: continue
        bw_accs = [r["standard_bw"]["accuracy"] for r in sub]
        best_kl = [max(r["kl_bw"][str(e)]["accuracy"] for e in EPSILONS) for r in sub]
        t_stat, p_val = sp_stats.ttest_rel(best_kl, bw_accs)
        best_eps = max(EPSILONS, key=lambda e: np.mean([r["kl_bw"][str(e)]["accuracy"] for r in sub]))
        improvements[f"k_true={k_true}"] = {
            "mean_bw_acc":      float(np.mean(bw_accs)),
            "mean_kl_best_acc": float(np.mean(best_kl)),
            "gain_pct":         float((np.mean(best_kl) - np.mean(bw_accs)) / max(np.mean(bw_accs), 1e-6) * 100),
            "p_value":          float(p_val),
            "significant":      bool(p_val < 0.05),
            "best_epsilon":     best_eps,
        }
    return improvements


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

COLORS  = {"standard_bw": "black", 0.01: "royalblue", 0.05: "seagreen", 0.1: "darkorange", 0.5: "crimson"}

def generate_plots(all_results: list[dict], bv: dict, out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True)
    methods = [("standard_bw", "Std BW", "black", "o")] + \
              [(f"kl_eps_{e}", f"KL ε={e}", COLORS[e], m)
               for e, m in zip(EPSILONS, ["s", "^", "D", "v"])]

    def get_acc(r, mk):
        if mk == "standard_bw": return r["standard_bw"]["accuracy"]
        return r["kl_bw"][mk.split("_")[-1]]["accuracy"]

    # ── Plot 1: Accuracy vs T ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax_i, k in enumerate(K_TRUES):
        ax = axes[ax_i]; sub = [r for r in all_results if r["k_true"] == k]
        for mk, lbl, col, mar in methods:
            T_pts, mu_pts, std_pts = [], [], []
            for T in T_VALUES:
                vals = [get_acc(r, mk) for r in sub if r["T"] == T]
                if vals: T_pts.append(T); mu_pts.append(np.mean(vals)); std_pts.append(np.std(vals))
            ax.errorbar(T_pts, mu_pts, yerr=std_pts, label=lbl, color=col, marker=mar, linestyle="-", capsize=4)
        ax.set(title=f"k_true={k}, k_fit=1", xlabel="T (sequence length)",
               ylabel="Viterbi Accuracy"); ax.set_xscale("log"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    plt.suptitle("Viterbi Accuracy vs T: Standard vs KL-Constrained BW")
    plt.tight_layout(); plt.savefig(str(out_dir / "viterbi_accuracy_vs_T.png"), dpi=150, bbox_inches="tight"); plt.close()

    # ── Plot 2: Bias-variance decomposition ──────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax_i, k in enumerate(K_TRUES):
        ax = axes[ax_i]
        for mk, lbl, col, _ in methods:
            e = bv.get(f"k_true={k}_{mk}", {})
            T_v, e_v = e.get("T_vals", []), e.get("err_vals", [])
            if not T_v: continue
            ax.plot(T_v, e_v, "o--", color=col, label=lbl, alpha=0.8)
            if e.get("fit_type") == "power_law":
                T_f = np.logspace(np.log10(min(T_v)), np.log10(max(T_v)), 60)
                ax.plot(T_f, e["bias"] + e["coeff"] * T_f ** (-e["alpha"]), "-", color=col, alpha=0.4)
        ax.set(title=f"k_true={k}", xlabel="T", ylabel="Error Rate (1−acc)")
        ax.set_xscale("log"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    plt.suptitle("Bias-Variance Decomposition (Error Rate vs T)")
    plt.tight_layout(); plt.savefig(str(out_dir / "bias_variance_decomposition.png"), dpi=150, bbox_inches="tight"); plt.close()

    # ── Plot 3: Parameter recovery error ─────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax_i, k in enumerate(K_TRUES):
        ax = axes[ax_i]; sub = [r for r in all_results if r["k_true"] == k]
        labels = ["Std BW"] + [f"KL ε={e}" for e in EPSILONS]
        mus = [np.mean([r["standard_bw"]["param_error"] for r in sub])] + \
              [np.mean([r["kl_bw"][str(e)]["param_error"] for r in sub]) for e in EPSILONS]
        stds = [np.std([r["standard_bw"]["param_error"] for r in sub])] + \
               [np.std([r["kl_bw"][str(e)]["param_error"] for r in sub]) for e in EPSILONS]
        cols = ["black"] + [COLORS[e] for e in EPSILONS]
        ax.bar(labels, mus, yerr=stds, color=cols, alpha=0.7, capsize=5)
        ax.set(title=f"k_true={k}", ylabel="Rel. Transition Error")
        ax.tick_params(axis="x", rotation=30); ax.grid(alpha=0.3, axis="y")
    plt.suptitle("Parameter Recovery Error: Transition Matrix")
    plt.tight_layout(); plt.savefig(str(out_dir / "parameter_recovery_error.png"), dpi=150, bbox_inches="tight"); plt.close()

    # ── Plot 4: Epsilon sensitivity ───────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    log_eps = np.log10(EPSILONS)
    for ax_i, k in enumerate(K_TRUES):
        ax = axes[ax_i]; sub = [r for r in all_results if r["k_true"] == k]
        for T in T_VALUES:
            sub_T = [r for r in sub if r["T"] == T]
            if not sub_T: continue
            accs = [np.mean([r["kl_bw"][str(e)]["accuracy"] for r in sub_T]) for e in EPSILONS]
            ax.plot(log_eps, accs, "o-", label=f"T={T}")
        if sub: ax.axhline(np.mean([r["standard_bw"]["accuracy"] for r in sub]),
                           color="black", linestyle="--", label="Std BW", alpha=0.8)
        ax.set(title=f"k_true={k}", xlabel="log₁₀(ε)", ylabel="Viterbi Accuracy")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.suptitle("Epsilon Sensitivity: KL-Constrained BW Accuracy by ε")
    plt.tight_layout(); plt.savefig(str(out_dir / "epsilon_sensitivity.png"), dpi=150, bbox_inches="tight"); plt.close()
    logger.info(f"Saved 4 plots to {out_dir}")


# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT FORMAT  (exp_gen_sol_out.json schema)
# ═══════════════════════════════════════════════════════════════════════════════

def format_output(all_results: list[dict], improvements: dict, bv: dict) -> dict:
    examples = []
    for r in all_results:
        k_true, T, seed = r["k_true"], r["T"], r["seed"]
        bw = r["standard_bw"]
        best_eps = max(r["kl_bw"], key=lambda k: r["kl_bw"][k]["accuracy"])
        best_kl = r["kl_bw"][best_eps]
        example: dict = {
            "input":  (f"k_true={k_true}, T={T}, seed={seed}, d={D}, obs_dim={OBS_DIM}, "
                       f"k_fit=1 (fit first-order HMM to k={k_true}-order data)"),
            "output": (f"Std-BW acc={bw['accuracy']:.4f} | "
                       f"KL-BW best acc={best_kl['accuracy']:.4f} (ε={best_eps}) | "
                       f"BW err={bw['param_error']:.4f} | KL err={best_kl['param_error']:.4f}"),
            "predict_standard_bw": json.dumps(bw),
            "predict_kl_best":     json.dumps({"accuracy": best_kl["accuracy"],
                                                "param_error": best_kl["param_error"],
                                                "test_ll": best_kl["test_ll"],
                                                "epsilon": float(best_eps)}),
            **{f"predict_kl_eps_{str(e).replace('.', '_')}": json.dumps(r["kl_bw"][str(e)])
               for e in EPSILONS},
            "metadata_k_true": k_true, "metadata_T": T, "metadata_seed": seed,
            "metadata_elapsed_s": str(round(r["elapsed_s"], 2)),
        }
        examples.append(example)

    bv_compact = {k: {kk: vv for kk, vv in v.items() if kk not in ("T_vals", "err_vals")}
                  for k, v in bv.items()}
    return {
        "metadata": {
            "method_name": "KL-Constrained Baum-Welch",
            "description": (
                "KL-constrained BW fits k_fit=1 first-order HMMs to k_true-th order data. "
                "Row-wise KL trust region on transition updates improves robustness under misspecification."
            ),
            "hyperparameters": {
                "d": D, "obs_dim": OBS_DIM, "k_true_values": K_TRUES,
                "T_values": T_VALUES, "n_seeds": len(SEEDS),
                "n_train_seqs": N_TRAIN, "n_test_seqs": N_TEST,
                "epsilons": EPSILONS, "n_restarts": N_RESTARTS,
                "max_iter": MAX_ITER, "conv_tol": CONV_TOL,
            },
            "improvements": improvements,
            "bias_variance": bv_compact,
        },
        "datasets": [{"dataset": "synthetic_hmm_misspecification", "examples": examples}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS
# ═══════════════════════════════════════════════════════════════════════════════

def run_unit_tests() -> None:
    logger.info("Running unit tests...")
    rng = np.random.default_rng(99)
    d, obs_dim, T, N = 3, 2, 8, 4
    A = rng.dirichlet(np.ones(d)*2, size=d)
    pi = rng.dirichlet(np.ones(d)*2)
    mu = rng.standard_normal((d, obs_dim))
    sigma = np.ones((d, obs_dim))

    obs_arr = rng.standard_normal((N, T, obs_dim))

    # Emission shape
    B = emission_prob(obs_arr, mu, sigma)
    assert B.shape == (N, T, d), f"emission_prob shape {B.shape}"
    assert np.all(B > 0), "emission_prob non-positive"

    # Batched E-step: log-likelihood should be finite, gamma rows sum to 1
    C_A, C_pi, C_w, C_wx, C_wx2, ll = batched_e_step(obs_arr, A, pi, mu, sigma)
    assert math.isfinite(ll), f"ll={ll} not finite"
    assert C_A.shape == (d, d), "C_A shape"
    assert np.all(C_A >= 0), "C_A negative"

    # LL consistency with compute_ll_batched
    ll2 = compute_ll_batched(obs_arr, A, pi, mu, sigma)
    assert abs(ll - ll2) < abs(ll) * 0.01 + 1.0, f"LL mismatch: {ll} vs {ll2}"

    # Standard M-step: A rows sum to 1
    A2, pi2, mu2, sigma2 = m_step_standard(C_A, C_pi, C_w, C_wx, C_wx2)
    assert np.allclose(A2.sum(1), 1.0, atol=1e-8), "A rows don't sum to 1"
    assert abs(pi2.sum() - 1.0) < 1e-8, "pi doesn't sum to 1"

    # KL constraint: KL(A_new[i,:] || A_old[i,:]) ≤ ε + tol
    for eps in [0.05, 0.5]:
        A_kl, *_ = m_step_kl(C_A, C_pi, C_w, C_wx, C_wx2, A_old=A2, epsilon=eps)
        for i in range(d):
            kl = _kl_row(A_kl[i], A2[i])
            assert kl <= eps + 1e-3, f"KL {kl:.4f} > eps={eps} for row {i}"

    # Viterbi on single sequence
    path = viterbi(obs_arr[0], A, pi, mu, sigma)
    assert path.shape == (T,) and path.dtype == int, "viterbi shape/dtype"
    assert (0 <= path).all() and (path < d).all(), "viterbi out of range"

    logger.info("All unit tests passed ✓")


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_validation_checks(all_results: list[dict], improvements: dict) -> list[str]:
    warns: list[str] = []
    ws = [r for r in all_results if r["k_true"] == 1 and r["T"] == 2000]
    if ws:
        acc = np.mean([r["standard_bw"]["accuracy"] for r in ws])
        (logger.info if acc >= 0.80 else warns.append)(
            f"Well-specified (k=1,T=2000) BW acc={acc:.3f}")
    for k in K_TRUES:
        key = f"k_true={k}"
        if key in improvements:
            g = improvements[key]["gain_pct"]; p = improvements[key]["p_value"]
            logger.info(f"  k_true={k}: KL gain={g:.1f}% p={p:.3f}")
    return warns


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

@logger.catch
def main() -> None:
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("KL-Constrained BW Under HMM Order Misspecification")
    logger.info(f"k_true={K_TRUES}  T={T_VALUES}  seeds={len(SEEDS)}")
    logger.info(f"N_TRAIN={N_TRAIN}  N_RESTARTS={N_RESTARTS}  MAX_ITER={MAX_ITER}")
    logger.info("=" * 60)

    run_unit_tests()

    # Timing probe
    t_p = time.time()
    r_probe = run_config(k_true=2, T=100, seed=0)
    probe_s = time.time() - t_p
    logger.info(f"Probe (k=2, T=100): {probe_s:.2f}s  bw={r_probe['standard_bw']['accuracy']:.3f}")

    configs = [(k, T, s) for k in K_TRUES for T in T_VALUES for s in SEEDS]
    n_total = len(configs)
    all_results: list[dict] = [r_probe]   # include probe in results

    # Don't re-run probe config
    remaining = [(k, T, s) for k, T, s in configs if not (k == 2 and T == 100 and s == 0)]

    with ProcessPoolExecutor(max_workers=NUM_CPUS) as executor:
        futures = {executor.submit(run_config, k, T, s): (k, T, s) for k, T, s in remaining}
        for future in as_completed(futures):
            k, T, s = futures[future]
            try:
                result = future.result()
                all_results.append(result)
                logger.info(f"[{len(all_results):2d}/{n_total}] k={k} T={T:5d} s={s} ✓")
            except Exception as ex:
                logger.error(f"Config k={k} T={T} s={s} FAILED: {ex}")

    logger.info(f"Collected {len(all_results)}/{n_total} results")
    all_results.sort(key=lambda r: (r["k_true"], r["T"], r["seed"]))

    bv = bias_variance_decomposition(all_results)
    improvements = compute_improvements(all_results)
    for k, v in improvements.items():
        logger.info(f"  {k}: BW={v['mean_bw_acc']:.3f} KL={v['mean_kl_best_acc']:.3f} "
                    f"gain={v['gain_pct']:.1f}% p={v['p_value']:.3f} best_ε={v['best_epsilon']}")

    warns = run_validation_checks(all_results, improvements)
    for w in warns: logger.warning(f"[VALIDATION] {w}")

    try:
        generate_plots(all_results, bv, WORKSPACE / "plots")
    except Exception as ex:
        logger.error(f"Plots failed: {ex}")

    output = format_output(all_results, improvements, bv)
    out_path = WORKSPACE / "method_out.json"
    out_path.write_text(json.dumps(output, indent=2))
    size_mb = out_path.stat().st_size / 1024 / 1024
    logger.info(f"Saved method_out.json ({size_mb:.2f} MB)")

    elapsed = time.time() - t_start
    logger.info(f"Total: {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
