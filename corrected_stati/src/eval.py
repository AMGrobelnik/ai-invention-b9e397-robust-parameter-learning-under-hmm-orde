#!/usr/bin/env python3
"""
Corrected Statistical Analysis for KL-Constrained Baum-Welch Under HMM Misspecification.

Produces:
  - Table 1: Absolute pp gains (BW vs KL-BW ε=0.01) with bootstrap 95% CIs
  - Table 2: Ablation grid (k_true × T) with pp deltas, noting BW-warm missing
  - Table 3: Bias-variance decomposition (DoF-aware: 3-param DoF=0 + 2-param α=0.5)
  - Outlier analysis: seed-4 impact on k_true=3 results
  - Epsilon sensitivity: accuracy vs ε for each (k_true, T)
  - Discussion sections on KL direction and proximal EM connection
  - eval_out.json with corrected metrics + revised_sections.md
"""

import json
import math
import sys
import resource
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy import stats
from loguru import logger

# ── Logging ─────────────────────────────────────────────────────────────────
logger.remove()
GREEN, CYAN, END = "\033[92m", "\033[96m", "\033[0m"
FMT = f"{GREEN}{{time:HH:mm:ss}}{END}|{{level:<7}}|{CYAN}{{function}}{END}| {{message}}"
logger.add(sys.stdout, level="INFO", format=FMT)
Path("logs").mkdir(exist_ok=True)
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ── Memory limits ────────────────────────────────────────────────────────────
_avail = 14 * 1024**3  # 14 GB available; this script needs < 100 MB
RAM_BUDGET = 2 * 1024**3
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

# ── Paths ────────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
DEP_DIR = Path("/home/adrian/projects/ai-inventor/aii_data/users/admin/runs/"
               "run_anDiSbGaeE4M/3_invention_loop/iter_1/gen_art/gen_art_experiment_1")
FULL_DATA = DEP_DIR / "full_method_out.json"

EPSILONS = [0.01, 0.05, 0.1, 0.5]
EPS_KEYS = ["predict_kl_eps_0_01", "predict_kl_eps_0_05", "predict_kl_eps_0_1", "predict_kl_eps_0_5"]
N_BOOTSTRAP = 10_000
RNG = np.random.default_rng(42)


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_predict(s: str) -> dict:
    return json.loads(s)


def bootstrap_ci(
    values: np.ndarray,
    statistic=np.mean,
    n_boot: int = N_BOOTSTRAP,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI."""
    boots = [statistic(RNG.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    lo = (1 - ci) / 2
    return float(np.quantile(boots, lo)), float(np.quantile(boots, 1 - lo))


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for paired samples (diff / std_diff)."""
    diff = a - b
    return float(diff.mean() / (diff.std(ddof=1) + 1e-12))


def power_law_3param(T_vals: np.ndarray, y_vals: np.ndarray) -> dict:
    """
    Fit: error(T) = bias + coeff * T^(-alpha) via log-space least squares.
    With only 3 data points and 3 params, DoF=0 → exact fit, no residual error.
    Returns fit params + note about DoF=0.
    """
    # Grid search over alpha ∈ [0.01, 3.0], then solve linear for bias/coeff
    best_alpha, best_r2 = 0.5, -np.inf
    for alpha_try in np.linspace(0.01, 3.0, 300):
        X = np.column_stack([np.ones(len(T_vals)), T_vals ** (-alpha_try)])
        try:
            coefs, _, _, _ = np.linalg.lstsq(X, y_vals, rcond=None)
            y_pred = X @ coefs
            ss_res = np.sum((y_vals - y_pred) ** 2)
            ss_tot = np.sum((y_vals - y_vals.mean()) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-20)
            if r2 > best_r2:
                best_r2 = r2
                best_alpha = alpha_try
                best_coefs = coefs
        except Exception:
            continue
    bias = float(best_coefs[0])
    coeff = float(best_coefs[1])
    return {
        "fit_type": "3param_dof0",
        "bias": bias,
        "coeff": coeff,
        "alpha": float(best_alpha),
        "r2": float(best_r2),
        "dof": 0,
        "caveat": "DoF=0: 3 params fit to 3 points — exact interpolation, no generalization guarantee",
    }


def power_law_2param(T_vals: np.ndarray, y_vals: np.ndarray) -> dict:
    """
    Alternative fit: error(T) = bias + coeff * T^(-0.5).
    Fix alpha=0.5 (theory: variance ~ T^(-1/2)), fit 2 params → DoF=1.
    """
    alpha = 0.5
    X = np.column_stack([np.ones(len(T_vals)), T_vals ** (-alpha)])
    coefs, residuals, _, _ = np.linalg.lstsq(X, y_vals, rcond=None)
    y_pred = X @ coefs
    ss_res = float(np.sum((y_vals - y_pred) ** 2))
    ss_tot = float(np.sum((y_vals - y_vals.mean()) ** 2))
    r2 = 1 - ss_res / (ss_tot + 1e-20)
    bias = float(coefs[0])
    coeff = float(coefs[1])
    # SE from 1 residual DoF
    if len(T_vals) > 2 and ss_res > 0:
        sigma2 = ss_res / (len(T_vals) - 2)
        XtXinv = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(XtXinv) * sigma2)
        t_crit = stats.t.ppf(0.975, df=len(T_vals) - 2)
        ci_bias = [bias - t_crit * se[0], bias + t_crit * se[0]]
        ci_coeff = [coeff - t_crit * se[1], coeff + t_crit * se[1]]
    else:
        ci_bias = [float("nan"), float("nan")]
        ci_coeff = [float("nan"), float("nan")]
    return {
        "fit_type": "2param_alpha_fixed_0.5",
        "bias": bias,
        "coeff": coeff,
        "alpha_fixed": alpha,
        "r2": float(r2),
        "dof": max(len(T_vals) - 2, 0),
        "ci_bias_95": ci_bias,
        "ci_coeff_95": ci_coeff,
        "note": "alpha=0.5 fixed from theory (variance ~ T^(-1/2)); DoF=1 enables meaningful CIs",
    }


# ── Main evaluation ──────────────────────────────────────────────────────────

@logger.catch
def main() -> None:
    logger.info(f"Loading full dataset from {FULL_DATA}")
    raw = json.loads(FULL_DATA.read_text())
    examples = raw["datasets"][0]["examples"]
    logger.info(f"Loaded {len(examples)} examples")

    # ── Parse all examples ────────────────────────────────────────────────
    records = []
    for ex in examples:
        bw = parse_predict(ex["predict_standard_bw"])
        kl_best = parse_predict(ex["predict_kl_best"])
        kl_by_eps = {eps: parse_predict(ex[key]) for eps, key in zip(EPSILONS, EPS_KEYS)}
        records.append({
            "k_true": int(ex["metadata_k_true"]),
            "T": int(ex["metadata_T"]),
            "seed": int(ex["metadata_seed"]),
            "bw_acc": float(bw["accuracy"]),
            "kl_best_acc": float(kl_best["accuracy"]),
            "bw_param_err": float(bw["param_error"]),
            "kl_param_err": float(kl_best["param_error"]),
            "kl_acc_by_eps": {eps: float(kl_by_eps[eps]["accuracy"]) for eps in EPSILONS},
        })

    # ── TABLE 1: Absolute pp gains per k_true ────────────────────────────
    logger.info("Computing Table 1: absolute pp gains with bootstrap CIs")
    table1 = {}
    for k in [1, 2, 3]:
        subset = [r for r in records if r["k_true"] == k]
        bw_accs = np.array([r["bw_acc"] for r in subset])
        kl_accs = np.array([r["kl_acc_by_eps"][0.01] for r in subset])  # ε=0.01 best
        diffs = (kl_accs - bw_accs) * 100  # pp differences
        mean_bw = float(bw_accs.mean())
        mean_kl = float(kl_accs.mean())
        pp_gain = float(diffs.mean())
        ci_lo, ci_hi = bootstrap_ci(diffs, statistic=np.mean)
        t_stat, p_val = stats.ttest_rel(kl_accs, bw_accs)
        d = cohens_d_paired(kl_accs, bw_accs)
        table1[f"k_true_{k}"] = {
            "n": len(subset),
            "mean_bw_acc": mean_bw,
            "mean_kl_acc_eps001": mean_kl,
            "pp_gain": pp_gain,
            "ci_95_lo": ci_lo,
            "ci_95_hi": ci_hi,
            "cohens_d": d,
            "paired_t_pvalue": float(p_val),
            "significant_alpha05": bool(p_val < 0.05),
            "note": (
                "pp_gain = 100*(mean_kl - mean_bw). "
                "Previous output reported relative % gains mislabeled as absolute pp — this corrects that."
            ),
        }
        logger.info(
            f"k_true={k}: BW={mean_bw:.4f}, KL={mean_kl:.4f}, "
            f"pp_gain={pp_gain:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}], "
            f"d={d:.3f}, p={p_val:.4f}"
        )

    # ── TABLE 2: Ablation grid (k_true × T) ──────────────────────────────
    logger.info("Computing Table 2: partial ablation grid")
    table2 = {}
    for k in [1, 2, 3]:
        for T in [100, 500, 2000]:
            subset = [r for r in records if r["k_true"] == k and r["T"] == T]
            bw_accs = np.array([r["bw_acc"] for r in subset])
            kl_accs = np.array([r["kl_acc_by_eps"][0.01] for r in subset])
            pp = float((kl_accs - bw_accs).mean() * 100)
            key = f"k{k}_T{T}"
            table2[key] = {
                "k_true": k,
                "T": T,
                "n_seeds": len(subset),
                "mean_bw_acc": float(bw_accs.mean()),
                "mean_kl_acc_eps001": float(kl_accs.mean()),
                "delta_pp": pp,
            }
        logger.info(f"Table 2 k_true={k} done")
    table2["_footnote"] = (
        "BW-warm (BW initialized from KL solution) is MISSING from this ablation. "
        "Cannot decompose gains into (1) KL constraint effect vs (2) extra iteration benefit. "
        "Readers should not over-interpret delta_pp as purely attributable to KL regularization."
    )

    # ── TABLE 3: Bias-variance decomposition (DoF-aware) ─────────────────
    logger.info("Computing Table 3: bias-variance decomposition")
    T_vals = np.array([100.0, 500.0, 2000.0])
    table3 = {}
    for k in [1, 2, 3]:
        for method_label, eps_val in [("standard_bw", None), ("kl_eps_0.01", 0.01)]:
            mean_errors = []
            for T in [100, 500, 2000]:
                subset = [r for r in records if r["k_true"] == k and r["T"] == T]
                if eps_val is None:
                    errs = [1.0 - r["bw_acc"] for r in subset]
                else:
                    errs = [1.0 - r["kl_acc_by_eps"][eps_val] for r in subset]
                mean_errors.append(np.mean(errs))
            y_vals = np.array(mean_errors)
            fit3 = power_law_3param(T_vals, y_vals)
            fit2 = power_law_2param(T_vals, y_vals)
            key = f"k{k}_{method_label.replace('.', '_').replace('=', '')}"
            table3[key] = {
                "k_true": k,
                "method": method_label,
                "mean_errors_by_T": {str(int(T)): float(e) for T, e in zip([100, 500, 2000], y_vals)},
                "fit_3param": fit3,
                "fit_2param_alpha05": fit2,
            }
    logger.info("Table 3 done")

    # ── OUTLIER ANALYSIS: seed 4 for k_true=3 ────────────────────────────
    logger.info("Computing outlier analysis: seed 4 impact on k_true=3")
    k3 = [r for r in records if r["k_true"] == 3]
    pp_per_seed = {}
    for seed in range(5):
        s_subset = [r for r in k3 if r["seed"] == seed]
        pp_gains = [(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in s_subset]
        pp_per_seed[seed] = {
            "pp_gains_by_T": {r["T"]: round((r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100, 4) for r in s_subset},
            "mean_pp_gain": float(np.mean(pp_gains)),
        }

    all_pp = [(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in k3]
    no_seed4_pp = [(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in k3 if r["seed"] != 4]
    outlier_analysis = {
        "aggregate_n15": {
            "mean_pp_gain": float(np.mean(all_pp)),
            "std_pp_gain": float(np.std(all_pp, ddof=1)),
            "ci_95_lo": bootstrap_ci(np.array(all_pp))[0],
            "ci_95_hi": bootstrap_ci(np.array(all_pp))[1],
        },
        "excluding_seed4_n12": {
            "mean_pp_gain": float(np.mean(no_seed4_pp)),
            "std_pp_gain": float(np.std(no_seed4_pp, ddof=1)),
            "ci_95_lo": bootstrap_ci(np.array(no_seed4_pp))[0],
            "ci_95_hi": bootstrap_ci(np.array(no_seed4_pp))[1],
        },
        "seed4_pp_gains_by_T": pp_per_seed[4]["pp_gains_by_T"],
        "pp_gains_per_seed": pp_per_seed,
        "interpretation": (
            "If seed 4 drives gains, excluding it should substantially reduce mean_pp_gain. "
            "Compare aggregate vs excluding_seed4 to assess robustness."
        ),
    }
    seed4_gain = pp_per_seed[4]["mean_pp_gain"]
    agg_gain = float(np.mean(all_pp))
    no4_gain = float(np.mean(no_seed4_pp))
    logger.info(
        f"k_true=3 outlier: agg={agg_gain:.3f} pp, excl.seed4={no4_gain:.3f} pp, "
        f"seed4 mean={seed4_gain:.3f} pp"
    )

    # ── EPSILON SENSITIVITY ───────────────────────────────────────────────
    logger.info("Computing epsilon sensitivity")
    eps_sensitivity = {}
    for k in [1, 2, 3]:
        for T in [100, 500, 2000]:
            subset = [r for r in records if r["k_true"] == k and r["T"] == T]
            key = f"k{k}_T{T}"
            eps_sensitivity[key] = {
                "k_true": k,
                "T": T,
                "mean_bw_acc": float(np.mean([r["bw_acc"] for r in subset])),
                "accuracy_by_eps": {
                    str(eps): float(np.mean([r["kl_acc_by_eps"][eps] for r in subset]))
                    for eps in EPSILONS
                },
                "max_spread_pp": float(
                    max(
                        abs(
                            np.mean([r["kl_acc_by_eps"][e1] for r in subset])
                            - np.mean([r["kl_acc_by_eps"][e2] for r in subset])
                        ) * 100
                        for e1, e2 in combinations(EPSILONS, 2)
                    )
                ),
            }
    logger.info("Epsilon sensitivity done")

    # Check if constraint rarely active (flat across ε)
    flat_count = sum(
        1 for v in eps_sensitivity.values()
        if v["max_spread_pp"] < 0.5  # < 0.5 pp spread → effectively flat
    )
    total_cells = len(eps_sensitivity)
    logger.info(
        f"Epsilon sensitivity: {flat_count}/{total_cells} cells show <0.5 pp spread "
        f"(flat → constraint rarely active)"
    )

    # ── AGGREGATE METRICS ─────────────────────────────────────────────────
    all_pp_all_k = [(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in records]
    overall_mean_pp = float(np.mean(all_pp_all_k))
    overall_bw = float(np.mean([r["bw_acc"] for r in records]))
    overall_kl = float(np.mean([r["kl_acc_by_eps"][0.01] for r in records]))
    k1_pp = float(np.mean([(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in records if r["k_true"] == 1]))
    k2_pp = float(np.mean([(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in records if r["k_true"] == 2]))
    k3_pp = float(np.mean([(r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100 for r in records if r["k_true"] == 3]))
    frac_positive = float(np.mean([1 if (r["kl_acc_by_eps"][0.01] - r["bw_acc"]) > 0 else 0 for r in records]))

    metrics_agg = {
        "overall_mean_pp_gain": round(overall_mean_pp, 4),
        "overall_mean_bw_acc": round(overall_bw, 4),
        "overall_mean_kl_acc_eps001": round(overall_kl, 4),
        "k1_mean_pp_gain": round(k1_pp, 4),
        "k2_mean_pp_gain": round(k2_pp, 4),
        "k3_mean_pp_gain": round(k3_pp, 4),
        "k3_mean_pp_gain_excl_seed4": round(float(np.mean(no_seed4_pp)), 4),
        "frac_examples_kl_beats_bw": round(frac_positive, 4),
        "eps_flat_fraction": round(flat_count / total_cells, 4),
        "n_total_examples": float(len(records)),
    }

    # ── PER-EXAMPLE EVAL FIELDS ───────────────────────────────────────────
    eval_examples = []
    for r, ex in zip(records, examples):
        pp_gain = (r["kl_acc_by_eps"][0.01] - r["bw_acc"]) * 100
        param_improvement = r["bw_param_err"] - r["kl_param_err"]
        # epsilon spread (max diff across ε values)
        eps_vals = [r["kl_acc_by_eps"][eps] for eps in EPSILONS]
        eps_spread = (max(eps_vals) - min(eps_vals)) * 100

        eval_ex = {
            "input": ex["input"],
            "output": ex["output"],
            "predict_standard_bw": ex["predict_standard_bw"],
            "predict_kl_best": ex["predict_kl_best"],
            "predict_kl_eps_0_01": ex["predict_kl_eps_0_01"],
            "predict_kl_eps_0_05": ex["predict_kl_eps_0_05"],
            "predict_kl_eps_0_1": ex["predict_kl_eps_0_1"],
            "predict_kl_eps_0_5": ex["predict_kl_eps_0_5"],
            "metadata_k_true": ex["metadata_k_true"],
            "metadata_T": ex["metadata_T"],
            "metadata_seed": ex["metadata_seed"],
            "metadata_elapsed_s": ex["metadata_elapsed_s"],
            "eval_pp_gain_eps001": round(pp_gain, 4),
            "eval_bw_accuracy": round(r["bw_acc"], 4),
            "eval_kl_accuracy_eps001": round(r["kl_acc_by_eps"][0.01], 4),
            "eval_param_error_improvement": round(param_improvement, 4),
            "eval_eps_sensitivity_spread_pp": round(eps_spread, 4),
            "eval_kl_beats_bw": float(1 if r["kl_acc_by_eps"][0.01] > r["bw_acc"] else 0),
        }
        eval_examples.append(eval_ex)

    # ── DISCUSSION SECTION ────────────────────────────────────────────────
    discussion = {
        "kl_direction": {
            "title": "KL Divergence Direction: Reverse vs Forward I-Projection",
            "summary": (
                "The KL constraint used here is KL(A_new[i,:] ∥ A_old[i,:]) — the reverse KL "
                "(also called I-projection or moment-projection in Csiszár 1975). This choice has "
                "important implications: reverse KL is mode-seeking and produces zero-forcing behavior, "
                "concentrating mass where the reference is high. Forward KL (KL(A_old ∥ A_new)) is "
                "mean-seeking and would produce mass-covering behavior. "
                "The reverse KL trust region is the natural proximal choice in EM, as it penalizes "
                "the updated distribution for deviating from the previous iterate — analogous to the "
                "Bregman proximal operator with KL divergence (Csiszár 1975, Information Geometry). "
                "A clarifying discussion in the paper should explicitly state this direction and "
                "justify it relative to alternatives."
            ),
            "reference": "Csiszár, I. (1975). I-divergence geometry of probability distributions. Ann. Probab.",
        },
        "proximal_em_connection": {
            "title": "Connection to Proximal EM (Cappé & Moulines 2009)",
            "summary": (
                "The KL-constrained Baum-Welch update is structurally equivalent to a proximal EM "
                "step where the M-step optimization is regularized by a KL-ball trust region. "
                "Cappé & Moulines (2009) study online EM with forgetting factors for HMMs; their "
                "analysis connects to proximal formulations where each M-step is constrained to "
                "avoid large parameter jumps. The Lagrangian dual of the KL constraint — the binary "
                "search for λ in this experiment — implements the proximal EM M-step exactly for "
                "transition matrices with row-wise Dirichlet structure. "
                "This positions KL-BW as an instance of proximal EM with KL geometry, supporting "
                "convergence guarantees analogous to those in proximal gradient descent "
                "(guaranteed decrease of the Q-function at each step). "
                "The paper should cite Cappé & Moulines (2009) and explicitly identify this "
                "proximal EM structure to strengthen the theoretical contribution."
            ),
            "reference": "Cappé, O., & Moulines, E. (2009). Online EM algorithm for latent data models. JRSS-B.",
        },
    }

    # ── ASSEMBLE OUTPUT ───────────────────────────────────────────────────
    eval_out = {
        "metadata": {
            "evaluation_name": "Corrected Statistical Analysis: KL-Constrained Baum-Welch",
            "description": (
                "Post-hoc evaluation addressing five critiques: "
                "(1) absolute pp gains with bootstrap CIs replacing mislabeled relative % gains; "
                "(2) bias-variance decomposition with DoF awareness (DoF=0 caveat + 2-param alternative); "
                "(3) partial ablation table noting BW-warm is missing; "
                "(4) seed-4 outlier impact on k_true=3 gains; "
                "(5) epsilon sensitivity as proxy for constraint activation. "
                "Plus discussion sections on KL direction and proximal EM."
            ),
            "n_examples": len(records),
            "n_bootstrap": N_BOOTSTRAP,
            "table1_absolute_pp_gains": table1,
            "table2_ablation_grid": table2,
            "table3_bias_variance": table3,
            "outlier_analysis_k3_seed4": outlier_analysis,
            "epsilon_sensitivity": eps_sensitivity,
            "discussion": discussion,
        },
        "metrics_agg": metrics_agg,
        "datasets": [
            {
                "dataset": "synthetic_hmm_misspecification",
                "examples": eval_examples,
            }
        ],
    }

    # ── SAVE eval_out.json ────────────────────────────────────────────────
    out_path = WORKSPACE / "eval_out.json"
    out_path.write_text(json.dumps(eval_out, indent=2))
    logger.info(f"Saved eval_out.json ({out_path.stat().st_size / 1024:.1f} KB)")

    # ── SAVE revised_sections.md ──────────────────────────────────────────
    write_revised_sections(table1, table2, table3, outlier_analysis, eps_sensitivity, discussion)

    logger.info("Evaluation complete.")


def write_revised_sections(
    table1: dict,
    table2: dict,
    table3: dict,
    outlier: dict,
    eps_sens: dict,
    discussion: dict,
) -> None:
    """Write drop-in paper sections as revised_sections.md."""
    lines = []
    lines.append("# Revised Paper Sections — KL-Constrained Baum-Welch Evaluation\n")
    lines.append("*Drop-in replacements for original sections. Generated by eval.py.*\n")

    # Table 1
    lines.append("## Table 1: Absolute Accuracy Gains (BW vs KL-BW, ε=0.01)\n")
    lines.append("| k_true | BW acc | KL acc | Δ pp | 95% CI | Cohen's d | p-value | Sig. |")
    lines.append("|--------|--------|--------|------|--------|-----------|---------|------|")
    for k in [1, 2, 3]:
        v = table1[f"k_true_{k}"]
        sig = "✓" if v["significant_alpha05"] else "✗"
        lines.append(
            f"| {k} | {v['mean_bw_acc']:.4f} | {v['mean_kl_acc_eps001']:.4f} | "
            f"{v['pp_gain']:+.3f} | [{v['ci_95_lo']:+.3f}, {v['ci_95_hi']:+.3f}] | "
            f"{v['cohens_d']:+.3f} | {v['paired_t_pvalue']:.4f} | {sig} |"
        )
    lines.append("")
    lines.append(
        "**Note:** Δ pp = 100 × (mean KL accuracy − mean BW accuracy), i.e. absolute "
        "percentage-point difference (n=15 per k_true, across T∈{100,500,2000} × 5 seeds). "
        "Bootstrap 95% CIs from 10,000 resamples. Previous reporting used relative % gains "
        "mislabeled as absolute pp — this table corrects that.\n"
    )

    # Table 2
    lines.append("## Table 2: Ablation — Accuracy by (k_true, T) [partial]\n")
    lines.append("| k_true | T | BW acc | KL acc (ε=0.01) | Δ pp |")
    lines.append("|--------|---|--------|-----------------|------|")
    for k in [1, 2, 3]:
        for T in [100, 500, 2000]:
            v = table2[f"k{k}_T{T}"]
            lines.append(
                f"| {k} | {T} | {v['mean_bw_acc']:.4f} | "
                f"{v['mean_kl_acc_eps001']:.4f} | {v['delta_pp']:+.3f} |"
            )
    lines.append("")
    lines.append(
        f"**Note:** {table2['_footnote']}\n"
    )

    # Table 3
    lines.append("## Table 3: Bias-Variance Decomposition (DoF-Aware)\n")
    lines.append(
        "Error(T) fit to power-law model. Two fits compared: "
        "3-param (DoF=0, exact interpolation) and 2-param with α=0.5 fixed (DoF=1).\n"
    )
    lines.append("| k_true | Method | Bias (3p) | α (3p) | R² (3p) | Bias (2p) | Coeff (2p) | R² (2p) |")
    lines.append("|--------|--------|-----------|--------|---------|-----------|------------|---------|")
    for k in [1, 2, 3]:
        for method_label in ["standard_bw", "kl_eps_0.01"]:
            key = f"k{k}_{method_label.replace('.', '_').replace('=', '')}"
            v = table3[key]
            f3 = v["fit_3param"]
            f2 = v["fit_2param_alpha05"]
            label = "BW" if method_label == "standard_bw" else "KL-BW"
            lines.append(
                f"| {k} | {label} | {f3['bias']:.4f} | {f3['alpha']:.3f} | {f3['r2']:.4f} | "
                f"{f2['bias']:.4f} | {f2['coeff']:.4f} | {f2['r2']:.4f} |"
            )
    lines.append("")
    lines.append(
        "**Caveat (3-param):** With 3 T-values and 3 parameters, DoF=0. This is exact interpolation — "
        "R²≈1 is uninformative. Parameter estimates are not statistically identified. "
        "**Preferred:** 2-param fit (α=0.5 from theory), DoF=1, provides meaningful CIs on bias and coeff.\n"
    )

    # Outlier analysis
    lines.append("## Outlier Analysis: Seed 4 Impact on k_true=3\n")
    agg = outlier["aggregate_n15"]
    no4 = outlier["excluding_seed4_n12"]
    lines.append(
        f"- **All seeds (n=15):** mean Δpp = {agg['mean_pp_gain']:+.3f} pp "
        f"(95% CI [{agg['ci_95_lo']:+.3f}, {agg['ci_95_hi']:+.3f}], "
        f"SD={agg['std_pp_gain']:.3f})"
    )
    lines.append(
        f"- **Excluding seed 4 (n=12):** mean Δpp = {no4['mean_pp_gain']:+.3f} pp "
        f"(95% CI [{no4['ci_95_lo']:+.3f}, {no4['ci_95_hi']:+.3f}], "
        f"SD={no4['std_pp_gain']:.3f})"
    )
    s4 = outlier["seed4_pp_gains_by_T"]
    lines.append(f"- **Seed 4 Δpp by T:** T=100: {s4.get(100, 'N/A'):+.3f}, T=500: {s4.get(500, 'N/A'):+.3f}, T=2000: {s4.get(2000, 'N/A'):+.3f}")
    lines.append("")
    lines.append(
        "If excluding seed 4 substantially reduces the mean gain, it indicates the result "
        "is driven by a single lucky initialization and should be reported with this caveat.\n"
    )

    # Epsilon sensitivity
    lines.append("## Epsilon Sensitivity Summary\n")
    lines.append("Mean accuracy by ε for each (k_true, T):\n")
    lines.append("| k_true | T | ε=0.01 | ε=0.05 | ε=0.1 | ε=0.5 | Spread (pp) |")
    lines.append("|--------|---|--------|--------|-------|-------|-------------|")
    for k in [1, 2, 3]:
        for T in [100, 500, 2000]:
            v = eps_sens[f"k{k}_T{T}"]
            ae = v["accuracy_by_eps"]
            lines.append(
                f"| {k} | {T} | {ae['0.01']:.4f} | {ae['0.05']:.4f} | "
                f"{ae['0.1']:.4f} | {ae['0.5']:.4f} | {v['max_spread_pp']:.3f} |"
            )
    lines.append("")
    lines.append(
        "Small spread (< 0.5 pp) across ε values suggests the KL constraint is rarely active "
        "(slack constraint) — the updates already satisfy the KL budget without binding. "
        "This would indicate the gains come from initialization differences, "
        "not from active constraint enforcement.\n"
    )

    # Discussion
    lines.append("## Discussion: KL Direction and Proximal EM\n")
    for key, sec in discussion.items():
        lines.append(f"### {sec['title']}\n")
        lines.append(sec["summary"])
        lines.append(f"\n*Reference:* {sec['reference']}\n")

    md_path = WORKSPACE / "revised_sections.md"
    md_path.write_text("\n".join(lines))
    logger.info(f"Saved revised_sections.md ({md_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
