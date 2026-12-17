# -*- coding: utf-8 -*-
"""Post-hoc multi-source Monte Carlo uncertainty and sensitivity check at x*.

Accompanies the multi-source uncertainty and RO/RBDO discussion (Comment 2.2):
1. Evaluates single-factor critical failure thresholds (SF_realized = 1.0) on
   the fabricated assembled prototype including its 0.15 N PLA shell
   (Fm = 72.85 N, G_tot = 2.02 N, W_sys = 25.68 N, SF_eff = 1.478) under the
   paper's conservative lumped l1 mechanics model (Eqs. (5) and (9));
2. Runs illustrative post-hoc Monte Carlo (MC) reliability evaluations
   (N_MC = 200,000) across five operational and surface-degradation scenarios
   covering friction mu, CoM offset h, pipe radius Rp (>= 100 mm rated domain),
   surface gap delta (interpolated from the validated Fig. 10(b) gap sweep),
   material/batch and mass tolerances, 90-deg rolling ripple (Fig. 10(a)),
   50-cycle scatter, and low-speed quasi-static dynamic disturbances
   (Response 1.7: additive translational demand <= 5% of worst-case Fd and
   sample-wise centrifugal unloading up to v_surf = 0.10 m/s);
3. Computes global first-order linear sensitivity rankings on S1 (Spearman rank
   correlation and squared Pearson correlation R^2 of ln(SF_realized) under
   independent inputs);
4. Runs baseline cross-checks (single-unit operational without batch factor,
   experimental gap-curve interpolation, COMSOL representative-angle anchor,
   and horizontal-pipe circumferential traversal).

Note: All probability distributions are illustrative post-hoc sensitivity
assumptions (anchored where available in laboratory measurements) rather than
site-wide empirically fitted field distributions, and magnetic adhesion is kept
conservatively at the Rp = 100 mm baseline over Rp >= 100 mm without
extrapolating the fixed-Rp neural surrogate.

Saves structured outputs to ``results_mc_uncertainty.json``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


# Fixed linkage dimensions from Section III-A Eq. (3) (mm)
L1_MM = 67.23
L2_MM = 39.56
L3_MM = 29.63
G_ACC = 9.81

# Validated Fig. 10(b) equivalent-gap sweep data at x* (12 points)
DELTA_PTS_MM = np.array(
    [0.7, 1.1, 1.5, 2.0, 2.4, 2.8, 3.3, 3.7, 4.2, 4.7, 5.2, 5.7], dtype=np.float64
)
FM_FEM_GAP_N = np.array(
    [127.10, 107.00, 90.30, 73.62, 63.60, 55.20, 45.60, 39.30, 33.30, 27.80, 24.10, 20.50],
    dtype=np.float64,
)
FM_EXP_GAP_N = np.array(
    [121.40, 101.20, 85.10, 72.30, 63.50, 56.60, 47.20, 40.00, 34.20, 28.60, 25.40, 22.60],
    dtype=np.float64,
)
G_FEM_NORM = FM_FEM_GAP_N / FM_FEM_GAP_N[3]  # normalized to delta = 2.0 mm (73.62 N)
G_EXP_NORM = FM_EXP_GAP_N / FM_EXP_GAP_N[3]  # normalized to delta = 2.0 mm (72.30 N)


def sample_truncnorm(
    rng: np.random.Generator, mean: float, sd: float, lo: float, hi: float, size: int
) -> np.ndarray:
    """Draw exact truncated normal samples on [lo, hi]."""
    a = (lo - mean) / sd
    b = (hi - mean) / sd
    return stats.truncnorm.rvs(a, b, loc=mean, scale=sd, size=size, random_state=rng)


def solve_alpha(rw_mm: float, rp_mm: np.ndarray | float) -> np.ndarray:
    """Solve rear-wheel deployment angle alpha (rad) from Eq. (3)."""
    rp = np.asarray(rp_mm, dtype=np.float64)
    A = rp + 2.0 * rw_mm + L3_MM
    B = L2_MM
    C = L1_MM / 2.0
    rmag = np.hypot(A, B)
    s = np.clip(C / rmag, -1.0, 1.0)
    phi = np.arctan2(B, A)
    asin_s = np.arcsin(s)
    a1 = np.clip(phi + asin_s, 0.0, np.pi / 2.0)
    a2 = np.clip(phi + (np.pi - asin_s), 0.0, np.pi / 2.0)
    r1 = np.abs(C - (A * np.sin(a1) - B * np.cos(a1)))
    r2 = np.abs(C - (A * np.sin(a2) - B * np.cos(a2)))
    return np.where(r1 <= r2, a1, a2)


def run_mc_scenario(
    rng: np.random.Generator,
    n_mc: int,
    *,
    name: str,
    fm_base: float = 72.85,
    gtot_base: float = 2.02,
    g_body: float = 19.62,
    rw_mm: float = 26.01,
    mu_mean: float = 0.353,
    mu_sd: float = 0.020,
    h_mean: float = 75.0,
    h_sd: float = 3.75,
    rp_mode: str = "tol",  # "tol": N_trunc(100, 1^2; [100, 103]); "range": U[100, 300]
    delta_mode: str = "local_010",  # "local_005", "local_010", "local_015", "coated_15_20"
    gap_curve: str = "fem",  # "fem" (lower normalized residual for delta > 2 mm) or "exp"
    sigma_mat: float = 0.020,
    sigma_g: float = 0.020,
    dyn_max: float = 0.05,
    v_surf_max: float = 0.10,  # 6 m/min rated inspection ceiling (Response 1.7)
    pose_mode: str = "worst",  # "worst" (Eq. 9), "horiz_pipe" (theta=90), "all_pose" (Eq. 5)
    return_vars: bool = False,
) -> tuple[dict, dict | None]:
    """Run one post-hoc MC scenario under the conservative lumped l1 model."""
    mu = sample_truncnorm(rng, mu_mean, mu_sd, 0.10, 0.60, n_mc)
    h = sample_truncnorm(rng, h_mean, h_sd, 50.0, 95.0, n_mc)

    if rp_mode == "tol":
        # Strictly within rated Rp >= 100 mm domain (half-normal on [100, 103] mm)
        rp = sample_truncnorm(rng, 100.0, 1.0, 100.0, 103.0, n_mc)
    elif rp_mode == "range":
        rp = rng.uniform(100.0, 300.0, n_mc)
    else:
        rp = np.full(n_mc, 100.0)

    if delta_mode == "local_005":
        delta = sample_truncnorm(rng, 2.0, 0.05, 1.5, 2.5, n_mc)
    elif delta_mode == "local_010":
        delta = sample_truncnorm(rng, 2.0, 0.10, 1.4, 2.6, n_mc)
    elif delta_mode == "local_015":
        delta = sample_truncnorm(rng, 2.0, 0.15, 1.3, 2.7, n_mc)
    elif delta_mode == "coated_15_20":
        delta = rng.uniform(1.5, 2.0, n_mc)
    else:
        delta = np.full(n_mc, 2.0)

    gnorm = G_FEM_NORM if gap_curve == "fem" else G_EXP_NORM
    gap_factor = np.interp(delta, DELTA_PTS_MM, gnorm)

    xi_mat = (
        sample_truncnorm(rng, 1.0, sigma_mat, 0.85, 1.15, n_mc)
        if sigma_mat > 0.0
        else np.ones(n_mc)
    )
    # Illustrative random-phase sinusoidal 90-deg Halbach ripple anchored to Fig. 10(a)
    phi_rip = rng.uniform(0.0, 2.0 * np.pi, n_mc)
    xi_rip = (73.58 / 73.62) + 0.01053 * np.sin(phi_rip)
    # Illustrative 50-cycle scatter (sigma_cyc = 0.48%, half the +-0.96% observed range)
    xi_cyc = sample_truncnorm(rng, 1.0, 0.0048, 0.97, 1.03, n_mc)

    xi_g = (
        sample_truncnorm(rng, 1.0, sigma_g, 0.90, 1.10, n_mc)
        if sigma_g > 0.0
        else np.ones(n_mc)
    )
    xi_gw = (
        sample_truncnorm(rng, 1.0, sigma_g, 0.90, 1.10, n_mc)
        if sigma_g > 0.0
        else np.ones(n_mc)
    )

    # Low-speed dynamic envelope from Response 1.6 & 1.7
    delta_dyn = rng.uniform(0.0, dyn_max, n_mc) if dyn_max > 0.0 else np.zeros(n_mc)
    v_surf = rng.uniform(0.0, v_surf_max, n_mc) if v_surf_max > 0.0 else np.zeros(n_mc)

    w_real = g_body * xi_g + 3.0 * gtot_base * xi_gw
    kappa = 1.0 + h / rp
    alpha = solve_alpha(rw_mm, rp)

    # Sample-wise centrifugal adhesion unloading (Response 1.6 Eq. & Response 1.7)
    fm_pre = fm_base * gap_factor * xi_mat * xi_rip * xi_cyc
    rp_m = rp * 1e-3
    r_cen = (w_real * (kappa * (v_surf ** 2) / (G_ACC * rp_m))) / (3.0 * fm_pre)
    fm_real = np.maximum(fm_pre * (1.0 - r_cen), 1e-9)

    # Additive translational dynamic demand <= 5% of worst-pose traction envelope (Response 1.7)
    t_worst_static = w_real * np.sqrt(1.0 + kappa ** 2) / (3.0 * mu)
    t_dyn_add = delta_dyn * t_worst_static

    if pose_mode == "worst":
        t_branch = t_worst_static + t_dyn_add
        r_branch = w_real / (1.0 + 2.0 * (np.cos(alpha) - mu * np.sin(alpha)))
        fa_req = np.maximum(t_branch, r_branch)
    elif pose_mode == "horiz_pipe":
        beta = rng.uniform(0.0, 2.0 * np.pi, n_mc)
        t_static = w_real * (kappa * np.abs(np.sin(beta))) / (3.0 * mu)
        t_branch = t_static + t_dyn_add
        r_branch = w_real * np.maximum(0.0, np.cos(beta)) / (
            1.0 + 2.0 * (np.cos(alpha) - mu * np.sin(alpha))
        )
        fa_req = np.maximum(t_branch, r_branch)
    else:
        theta = rng.uniform(0.0, np.pi, n_mc)
        beta = rng.uniform(0.0, 2.0 * np.pi, n_mc)
        t_static = (
            w_real
            * (np.abs(np.cos(theta)) + kappa * np.abs(np.sin(theta) * np.sin(beta)))
            / (3.0 * mu)
        )
        t_branch = t_static + t_dyn_add
        r_branch = w_real * np.maximum(0.0, np.sin(theta) * np.cos(beta)) / (
            1.0 + 2.0 * (np.cos(alpha) - mu * np.sin(alpha))
        )
        fa_req = np.maximum(t_branch, r_branch)

    demand_ratio = fa_req / fm_real
    sf_real = fm_real / fa_req
    rel_pct = float(np.mean(sf_real >= 1.0) * 100.0)
    pf_pct = float(np.mean(sf_real < 1.0) * 100.0)
    n_fail = int(np.sum(sf_real < 1.0))
    # Exact one-sided 95% Clopper-Pearson upper bound on failure probability
    pf_upper_95 = float(stats.beta.ppf(0.95, n_fail + 1, n_mc - n_fail))
    q01, q1, q5, q50 = [float(v) for v in np.quantile(sf_real, [0.001, 0.01, 0.05, 0.50])]

    summary: dict = {
        "scenario": name,
        "n_mc": n_mc,
        "empirical_no_slip_pct": rel_pct,
        "empirical_failure_pct": pf_pct,
        "n_failures": n_fail,
        "pf_upper_95_clopper_pearson": pf_upper_95,
        "reliability_lower_95_pct": (1.0 - pf_upper_95) * 100.0,
        "mean_demand_ratio": float(np.mean(demand_ratio)),
        "q0_1_sf": q01,
        "q1_sf": q1,
        "q5_sf": q5,
        "median_sf": q50,
    }
    if pose_mode == "worst":
        summary["mean_sf"] = float(np.mean(sf_real))
        summary["sd_sf"] = float(np.std(sf_real, ddof=1))
    else:
        # Mean/SD of 1/demand_ratio can be heavy-tailed near zero-gravity poses; report quantiles only
        summary["mean_sf"] = None
        summary["sd_sf"] = None

    print(
        f"  {name:58s} | R={rel_pct:8.4f}% (fail={n_fail:5d}, U95={pf_upper_95:.2e}) | "
        f"med={q50:.3f} | q5/q1/q0.1={q5:.3f}/{q1:.3f}/{q01:.3f}",
        flush=True,
    )

    if not return_vars:
        return summary, None

    var_dict = {
        "sf_real": sf_real,
        "mu": mu,
        "delta": delta,
        "xi_mat": xi_mat,
        "h": h,
        "xi_G": xi_g,
        "xi_Gw": xi_gw,
        "delta_dyn": delta_dyn,
        "xi_rip": xi_rip,
        "xi_cyc": xi_cyc,
        "Rp": rp,
        "v_surf": v_surf,
    }
    return summary, var_dict


def main() -> None:
    out_dir = Path(__file__).resolve().parent

    # ------------------------------------------------------------------
    # 1. Baseline and single-factor critical failure thresholds at x*
    # ------------------------------------------------------------------
    fm0 = 72.85
    gtot0 = 2.02
    g_body = 19.62
    w0 = g_body + 3.0 * gtot0  # 25.68 N
    mu0 = 0.35
    h0 = 75.0
    rp0 = 100.0
    rw0 = 26.01
    kappa0 = 1.0 + h0 / rp0  # 1.75
    alpha0_deg = float(np.degrees(solve_alpha(rw0, rp0)))
    fd0 = w0 * math.hypot(1.0, kappa0) / (3.0 * mu0)
    sf0 = fm0 / fd0  # 1.4778

    # Three-point log-linear slope fit on [1.5, 2.0, 2.4] mm (MC uses piecewise linear interp)
    k_fem_3pt = float(-np.polyfit(DELTA_PTS_MM[2:5] - 2.0, np.log(G_FEM_NORM[2:5]), 1)[0])
    k_exp_3pt = float(-np.polyfit(DELTA_PTS_MM[2:5] - 2.0, np.log(G_EXP_NORM[2:5]), 1)[0])

    mu_crit = w0 * math.hypot(1.0, kappa0) / (3.0 * fm0)
    kappa_crit = math.sqrt((3.0 * mu0 * fm0 / w0) ** 2 - 1.0)
    h_crit = rp0 * (kappa_crit - 1.0)
    w_crit = 3.0 * mu0 * fm0 / math.hypot(1.0, kappa0)
    fm_crit = fd0
    delta_crit_fem = float(np.interp(fd0 / fm0, G_FEM_NORM[::-1], DELTA_PTS_MM[::-1]))
    delta_crit_exp = float(np.interp(fd0 / fm0, G_EXP_NORM[::-1], DELTA_PTS_MM[::-1]))
    dyn_crit_pct = (sf0 - 1.0) * 100.0

    thresholds = {
        "baseline": {
            "Fm_N": fm0,
            "G_tot_N": gtot0,
            "G_body_N": g_body,
            "W_sys_N": w0,
            "Fd_N": fd0,
            "SF_eff": sf0,
            "alpha_deg": alpha0_deg,
            "gap_3pt_log_slope_fem_per_mm": k_fem_3pt,
            "gap_3pt_log_slope_exp_per_mm": k_exp_3pt,
        },
        "single_factor_to_sf1": {
            "mu_crit": mu_crit,
            "mu_drop_sigma_from_nom035": (mu0 - mu_crit) / 0.020,
            "delta_crit_fem_mm": delta_crit_fem,
            "delta_crit_exp_mm": delta_crit_exp,
            "h_crit_mm": h_crit,
            "h_increase_pct": (h_crit - h0) / h0 * 100.0,
            "W_crit_N": w_crit,
            "W_increase_pct": (w_crit - w0) / w0 * 100.0,
            "Fm_crit_N": fm_crit,
            "Fm_drop_pct": (fm0 - fm_crit) / fm0 * 100.0,
            "dyn_crit_pct": dyn_crit_pct,
        },
    }

    print("=== 1. Prototype Baseline & Single-Factor Failure Thresholds ===", flush=True)
    print(f"  Assembled prototype incl. PLA: Fm={fm0:.2f} N, W={w0:.2f} N, Fd={fd0:.3f} N, SF_eff={sf0:.4f}")
    print(f"  mu_crit={mu_crit:.4f} (-{(mu0-mu_crit)/0.02:.2f} sigma), delta_crit={delta_crit_fem:.2f}/{delta_crit_exp:.2f} mm")
    print(f"  h_crit={h_crit:.2f} mm (+{(h_crit-h0)/h0*100:.1f}%), W_crit={w_crit:.2f} N (+{(w_crit-w0)/w0*100:.1f}%), Fm_crit={fm_crit:.2f} N (-{(fm0-fm_crit)/fm0*100:.1f}%)")

    # ------------------------------------------------------------------
    # 2. Main illustrative MC scenarios (N_MC = 200,000)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261215)
    n_mc = 200_000
    print("\n=== 2. Main Post-Hoc MC Scenarios (N_MC = 200,000) ===", flush=True)

    s1_sum, s1_vars = run_mc_scenario(
        rng, n_mc,
        name="S1: Rated worst-pose (mu=0.353+-0.020, d=2+-0.10, mat=2%)",
        mu_mean=0.353, mu_sd=0.020, delta_mode="local_010", sigma_mat=0.020,
        rp_mode="tol", pose_mode="worst", return_vars=True,
    )
    s2_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="S2: Rated widened tol (mu=0.350+-0.025, d=2+-0.15, mat=3%)",
        mu_mean=0.350, mu_sd=0.025, delta_mode="local_015", sigma_mat=0.030,
        rp_mode="tol", pose_mode="worst",
    )
    s3_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="S3: Multi-pipe & uniform-angle (Rp~U[100,300], d~U[1.5,2])",
        mu_mean=0.353, mu_sd=0.020, delta_mode="coated_15_20", sigma_mat=0.020,
        rp_mode="range", pose_mode="all_pose",
    )
    s4_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="S4: Moderate mu degradation (mu=0.310+-0.025, d=2+-0.10)",
        mu_mean=0.310, mu_sd=0.025, delta_mode="local_010", sigma_mat=0.020,
        rp_mode="tol", pose_mode="worst",
    )
    s5_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="S5: Severe mu degradation (mu=0.290+-0.030, d=2+-0.10)",
        mu_mean=0.290, mu_sd=0.030, delta_mode="local_010", sigma_mat=0.020,
        rp_mode="tol", pose_mode="worst",
    )

    # ------------------------------------------------------------------
    # 3. Baseline & operating cross-checks
    # ------------------------------------------------------------------
    print("\n=== 3. Cross-Check Scenarios (N_MC = 200,000) ===", flush=True)
    c1_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="C1: Single-unit proto operational (mat=0%, d=2+-0.05)",
        mu_mean=0.353, mu_sd=0.020, delta_mode="local_005", sigma_mat=0.0, sigma_g=0.020,
        rp_mode="tol", pose_mode="worst",
    )
    c2_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="C2: S1 using Exp gap curve instead of FEM gap curve",
        mu_mean=0.353, mu_sd=0.020, delta_mode="local_010", sigma_mat=0.020,
        gap_curve="exp", rp_mode="tol", pose_mode="worst",
    )
    c3_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="C3: S1 anchored at COMSOL rep-angle (Fm=73.62, G_tot=2.07)",
        fm_base=73.62, gtot_base=2.07, mu_mean=0.353, mu_sd=0.020,
        delta_mode="local_010", sigma_mat=0.020, rp_mode="tol", pose_mode="worst",
    )
    c4_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="C4: Horizontal pipe (theta=90, beta~U) under S1 rated",
        mu_mean=0.353, mu_sd=0.020, delta_mode="local_010", sigma_mat=0.020,
        rp_mode="tol", pose_mode="horiz_pipe",
    )
    c5_sum, _ = run_mc_scenario(
        rng, n_mc,
        name="C5: Horizontal pipe (theta=90, beta~U) under S5 severe mu",
        mu_mean=0.290, mu_sd=0.030, delta_mode="local_010", sigma_mat=0.020,
        rp_mode="tol", pose_mode="horiz_pipe",
    )

    # ------------------------------------------------------------------
    # 4. Global first-order linear sensitivity ranking on S1
    #    (independent inputs: squared Pearson correlation R^2 of ln(SF))
    # ------------------------------------------------------------------
    assert s1_vars is not None
    sf_s1 = s1_vars["sf_real"]
    log_sf = np.log(sf_s1)
    param_keys = [
        "mu", "delta", "xi_mat", "h", "xi_G",
        "delta_dyn", "xi_rip", "xi_Gw", "xi_cyc", "Rp", "v_surf",
    ]
    sensitivity = []
    for key in param_keys:
        arr = s1_vars[key]
        rho, _ = stats.spearmanr(arr, sf_s1)
        r_lin = float(np.corrcoef(arr, log_sf)[0, 1])
        r2_pct = (r_lin ** 2) * 100.0
        sensitivity.append(
            {
                "parameter": key,
                "spearman_rho": float(rho),
                "log_sf_linear_r2_pct": r2_pct,
            }
        )
    sensitivity.sort(key=lambda r: -r["log_sf_linear_r2_pct"])

    print("\n=== 4. First-Order Linear Sensitivity Ranking of ln(SF_realized) on S1 ===", flush=True)
    for row in sensitivity:
        print(
            f"  {row['parameter']:10s}: Spearman rho = {row['spearman_rho']:+.4f}, "
            f"linear R^2 = {row['log_sf_linear_r2_pct']:5.2f}%",
            flush=True,
        )
    print(f"  Sum of marginal R^2 shares = {sum(r['log_sf_linear_r2_pct'] for r in sensitivity):.2f}%", flush=True)

    payload = {
        "seed": 20261215,
        "n_mc": n_mc,
        "thresholds": thresholds,
        "main_scenarios": [s1_sum, s2_sum, s3_sum, s4_sum, s5_sum],
        "crosscheck_scenarios": [c1_sum, c2_sum, c3_sum, c4_sum, c5_sum],
        "sensitivity_s1_log_sf_linear_r2": sensitivity,
    }
    out_json = out_dir / "results_mc_uncertainty.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved structured outputs to {out_json}", flush=True)


if __name__ == "__main__":
    main()
