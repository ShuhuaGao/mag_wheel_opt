# -*- coding: utf-8 -*-
"""Safety-factor margin, feasibility-cost sweep, and joint-scenario verification.

Accompanies the safety-factor engineering justification (Comment 1.6):
1. Full 5,490-sample COMSOL dataset statistics across SF thresholds;
2. 5-seed batched coupled-constraint GA--DE sweep over SF in
   {1.50, 1.75, 2.00, 2.10, 2.25, 2.50, 3.00} and a 5-seed max-SF search on the
   deployed FT-Transformer checkpoint (``runs/ft_transformer_plus/model.pt``);
3. Everyday non-worst-case operating effective safety factors at x*;
4. Prototype-anchored joint adverse operational scenario verification
   (starting from the fabricated prototype including the 0.15 N PLA shell to
   avoid double-counting fabrication tolerances and enclosure weight).

Saves structured outputs to ``results_safety_factor_margin.json`` without
modifying ``results_boundary_reliability.json``.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SURR_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SURR_DIR))
import optimize_ft_transformer_plus as opt


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    csv_path = SURR_DIR / "data" / "lhs_dynamic_incremental-2mm_filtered.csv"
    df = pd.read_csv(csv_path)

    X = df[["d", "w", "n1", "R"]].to_numpy(dtype=np.float32)
    Y = df[["Fy_N", "G_N", "Fy_over_G"]].to_numpy(dtype=np.float32)

    # Exact 75/15/10 training split matching runs/ft_transformer_plus/config.txt (seed=45)
    X_tr, _, Y_tr, _ = train_test_split(
        X, Y, test_size=0.25, random_state=45, shuffle=True
    )
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(Y_tr)

    model = opt.load_model(str(SURR_DIR / "runs" / "ft_transformer_plus"), "model.pt", "gelu")
    model.eval()

    lo = np.array([3.0, 10.0, 0.33, 20.0], dtype=np.float64)
    hi = np.array([20.0, 35.0, 3.0, 30.0], dtype=np.float64)
    span = hi - lo

    mu_nom = 0.35
    h_mm = 75.0
    Rp_min = 100.0
    kappa = 1.0 + h_mm / Rp_min  # 1.75
    k1 = math.hypot(1.0, kappa) / (3.0 * mu_nom)
    G_body = 2.0 * 9.81  # 19.62 N

    @torch.no_grad()
    def predict_batch(X_in: np.ndarray, bs: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X_in, dtype=np.float32)
        outs = []
        for i in range(0, len(X_arr), bs):
            xs = sx.transform(X_arr[i : i + bs]).astype(np.float32)
            ys = model(torch.tensor(xs, dtype=torch.float32, device=opt.device)).cpu().numpy()[:, :3]
            outs.append(sy.inverse_transform(ys).astype(np.float64))
        yp = np.vstack(outs)
        return yp[:, 0], yp[:, 1]

    # ------------------------------------------------------------------
    # 1. Full 5,490 COMSOL dataset SF statistics
    # ------------------------------------------------------------------
    alphas_csv = np.array([opt.solve_alpha_for_R(float(r))[0] for r in df["R"]], dtype=np.float64)
    Fd_csv = opt.required_Fy_min(df["G_N"].to_numpy(dtype=np.float64), alphas_csv)
    SF_csv = df["Fy_N"].to_numpy(dtype=np.float64) / Fd_csv
    df["Fd_N"] = Fd_csv
    df["SF"] = SF_csv

    idx_max_sf = int(np.argmax(SF_csv))
    row_max_sf = df.iloc[idx_max_sf]
    comsol_thresholds = []
    base_min_G0 = float(df[df["SF"] >= 1.50]["G_N"].min())

    print("=== 1. 5,490 COMSOL Dataset SF Distribution ===", flush=True)
    print(
        f"  SF range: [{SF_csv.min():.4f}, {SF_csv.max():.4f}], median={np.median(SF_csv):.4f}",
        flush=True,
    )
    for thr in [1.00, 1.50, 1.75, 2.00, 2.10, 2.25, 2.50, 3.00]:
        sub = df[df["SF"] >= thr]
        cnt = int(len(sub))
        if cnt > 0:
            min_g0 = float(sub["G_N"].min())
            max_eta = float(sub["Fy_over_G"].max())
            delta_min_g0 = 100.0 * (min_g0 - base_min_G0) / base_min_G0
        else:
            min_g0 = None
            max_eta = None
            delta_min_g0 = None
        entry = {
            "sf_threshold": thr,
            "feasible_count": cnt,
            "feasible_pct": 100.0 * cnt / len(df),
            "min_G0_N": min_g0,
            "delta_min_G0_vs_1p5_pct": delta_min_g0,
            "max_eta": max_eta,
        }
        comsol_thresholds.append(entry)
        g_str = f"{min_g0:.4f} N ({delta_min_g0:+.2f}%)" if min_g0 is not None else "N/A"
        e_str = f"{max_eta:.3f}" if max_eta is not None else "N/A"
        print(
            f"  SF >= {thr:4.2f}: {cnt:4d}/{len(df)} ({entry['feasible_pct']:5.2f}%) | "
            f"min_G0={g_str} | max_eta={e_str}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. 5-seed coupled-constraint GA--DE SF sweep & max-SF search
    # ------------------------------------------------------------------
    def eval_batch(X_in: np.ndarray, sf_target: float):
        Fm, G0 = predict_batch(X_in)
        Fd = (G_body + 3.0 * G0) * k1
        viol = np.maximum(0.0, sf_target * Fd - Fm) + 1000.0 * np.maximum(
            0.0, 10.0 - (X_in[:, 3] - X_in[:, 0])
        )
        eta = Fm / np.maximum(G0, 1e-8)
        return Fm, G0, Fd, viol, eta

    def clamp_mat(M: np.ndarray) -> np.ndarray:
        M = np.clip(M, lo, hi)
        bad = (M[:, 3] - M[:, 0]) < 10.0
        if np.any(bad):
            M[bad, 0] = np.minimum(M[bad, 0], M[bad, 3] - 10.0)
        return M

    def batch_repair(children, parents, c_viol, p_viol, sf_target: float):
        need = np.where((c_viol > 0.0) & (c_viol <= 5.0))[0]
        if not len(need):
            return children
        out = children.copy()
        fp_idx = need[p_viol[need] <= 1e-12]
        if len(fp_idx):
            ts = 1.0 - np.arange(1, 20) / 20.0
            cands = (
                (1.0 - ts[None, :, None]) * parents[fp_idx, None, :]
                + ts[None, :, None] * children[fp_idx, None, :]
            )
            flat = clamp_mat(cands.reshape(-1, 4))
            _, _, _, v_flat, _ = eval_batch(flat, sf_target)
            v_mat = v_flat.reshape(len(fp_idx), 19)
            for i_row, idx in enumerate(fp_idx):
                ok = np.where(v_mat[i_row] <= 1e-12)[0]
                out[idx] = flat[i_row * 19 + ok[0]] if len(ok) else parents[idx].copy()
        ip_idx = need[p_viol[need] > 1e-12]
        if len(ip_idx):
            z = (children[ip_idx] - lo) / span
            zt = np.mod(z[:, None, :] + 0.02 * np.random.normal(size=(len(ip_idx), 10, 4)), 2.0)
            zt = np.where(zt <= 1.0, zt, 2.0 - zt)
            flat = clamp_mat((lo + zt * span).reshape(-1, 4))
            _, _, _, v_flat, _ = eval_batch(flat, sf_target)
            v_mat = v_flat.reshape(len(ip_idx), 10)
            for i_row, idx in enumerate(ip_idx):
                ok = np.where(v_mat[i_row] <= 1e-12)[0]
                if len(ok):
                    out[idx] = flat[i_row * 10 + ok[0]]
        return out

    def run_gade(sf_target: float, seed: int, mode: str = "max_eta"):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        pop_size = 100
        pop = np.vstack(
            [lo + opt.lhs_sample(75, 4) * span, opt.edge_samples(20), lo + np.random.rand(5, 4) * span]
        )
        pop = clamp_mat(pop)
        mut_sigma = np.array([1.5, 1.5, 0.08, 1.2])
        best = None

        for gen in range(1, 81):
            eps = 6.0 * max(0.0, 1.0 - min(gen - 1, 12) / 12.0)
            Fm, G0, Fd, viol, eta = eval_batch(pop, sf_target)
            sf_vals = Fm / Fd
            score = eta if mode == "max_eta" else sf_vals
            feas = np.where((G0 > 0.0) & (viol <= 1e-12) & ((pop[:, 3] - pop[:, 0]) >= 10.0))[0]
            if len(feas):
                j = feas[np.argmax(score[feas])]
                if best is None or score[j] > best[0]:
                    best = (
                        float(score[j]),
                        pop[j].copy(),
                        float(Fm[j]),
                        float(G0[j]),
                        float(Fd[j]),
                        float(eta[j]),
                        float(sf_vals[j]),
                    )

            de_idx = np.random.choice(pop_size, size=25, replace=False)
            trials = np.empty((25, 4))
            for k, idx in enumerate(de_idx):
                r1, r2, r3 = np.random.choice(
                    [j for j in range(pop_size) if j != idx], size=3, replace=False
                )
                v = pop[r1] + 0.5 * (pop[r2] - pop[r3])
                m = np.random.rand(4) < 0.5
                m[np.random.randint(4)] = True
                trials[k] = np.where(m, v, pop[idx])
            trials = clamp_mat(trials)
            _, _, _, t_viol, _ = eval_batch(trials, sf_target)
            trials = batch_repair(trials, pop[de_idx], t_viol, viol[de_idx], sf_target)
            t_Fm, t_G0, t_Fd, t_viol, t_eta = eval_batch(trials, sf_target)
            t_score = t_eta if mode == "max_eta" else (t_Fm / t_Fd)
            for k, idx in enumerate(de_idx):
                fc = (t_G0[k] > 0.0) and (t_viol[k] <= eps)
                fi = (G0[idx] > 0.0) and (viol[idx] <= eps)
                win = (
                    (fc and not fi)
                    or (fc and fi and t_score[k] > score[idx])
                    or ((not fc) and (not fi) and t_viol[k] < viol[idx])
                )
                if win:
                    pop[idx] = trials[k]
                    Fm[idx], G0[idx], Fd[idx], viol[idx], eta[idx], score[idx] = (
                        t_Fm[k],
                        t_G0[k],
                        t_Fd[k],
                        t_viol[k],
                        t_eta[k],
                        t_score[k],
                    )

            order = sorted(
                range(pop_size),
                key=lambda i: (1, score[i]) if (G0[i] > 0.0 and viol[i] <= eps) else (0, -viol[i]),
                reverse=True,
            )
            elites = pop[order[:2]].copy()
            children, parents, p_viols = [], [], []

            def pick():
                a, b = np.random.choice(pop_size, size=2, replace=False)
                fa = (G0[a] > 0.0) and (viol[a] <= eps)
                fb = (G0[b] > 0.0) and (viol[b] <= eps)
                win_a = (
                    (fa and not fb)
                    or (fa and fb and score[a] > score[b])
                    or ((not fa) and (not fb) and viol[a] < viol[b])
                )
                return a if win_a else b

            while len(children) < 98:
                i1, i2 = pick(), pick()
                p1, p2 = pop[i1].copy(), pop[i2].copy()
                if np.random.rand() < 0.9:
                    m = np.random.rand(4) < 0.5
                    c1, c2 = np.where(m, p2, p1), np.where(m, p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                for c, p, pv in ((c1, p1, viol[i1]), (c2, p2, viol[i2])):
                    if len(children) >= 98:
                        break
                    mm = np.random.rand(4) < 0.45
                    c = c + mm * np.random.normal(0.0, mut_sigma)
                    children.append(c)
                    parents.append(p)
                    p_viols.append(pv)
            children = clamp_mat(np.asarray(children))
            _, _, _, cv, _ = eval_batch(children, sf_target)
            children = batch_repair(children, np.asarray(parents), cv, np.asarray(p_viols), sf_target)
            pop = np.vstack([elites, children])

        Fm, G0, Fd, viol, eta = eval_batch(pop, sf_target)
        sf_vals = Fm / Fd
        score = eta if mode == "max_eta" else sf_vals
        feas = np.where((G0 > 0.0) & (viol <= 1e-12) & ((pop[:, 3] - pop[:, 0]) >= 10.0))[0]
        if len(feas):
            j = feas[np.argmax(score[feas])]
            if best is None or score[j] > best[0]:
                best = (
                    float(score[j]),
                    pop[j].copy(),
                    float(Fm[j]),
                    float(G0[j]),
                    float(Fd[j]),
                    float(eta[j]),
                    float(sf_vals[j]),
                )
        return best

    seeds = [2025, 2026, 2027, 2028, 2029]
    print("\n=== 2. 5-Seed Surrogate GA--DE SF Sweep & Max-SF Search ===", flush=True)
    max_sf_runs = [r for r in (run_gade(0.0, s, mode="max_sf") for s in seeds) if r is not None]
    best_max_sf = max(max_sf_runs, key=lambda r: r[6])
    max_sf_summary = {
        "feasible_seeds": len(max_sf_runs),
        "total_seeds": len(seeds),
        "best_x": [float(v) for v in best_max_sf[1]],
        "Fm_N": float(best_max_sf[2]),
        "G0_N": float(best_max_sf[3]),
        "W_N": float(G_body + 3.0 * best_max_sf[3]),
        "Fd_N": float(best_max_sf[4]),
        "eta": float(best_max_sf[5]),
        "sf_max": float(best_max_sf[6]),
    }
    print(
        f"  Max-SF search: SF_max={max_sf_summary['sf_max']:.4f} at "
        f"x=({best_max_sf[1][0]:.2f}, {best_max_sf[1][1]:.2f}, {best_max_sf[1][2]:.2f}, {best_max_sf[1][3]:.2f}) | "
        f"Fm={best_max_sf[2]:.2f} N, G0={best_max_sf[3]:.3f} N, eta={best_max_sf[5]:.3f}",
        flush=True,
    )

    sf_sweep_results = []
    base_G0_surr = base_W_surr = base_eta_surr = None
    for sf_t in [1.50, 1.75, 2.00, 2.10, 2.25, 2.50, 3.00]:
        raw_runs = [run_gade(sf_t, s, mode="max_eta") for s in seeds]
        ok_runs = [r for r in raw_runs if r is not None]
        if not ok_runs:
            entry = {
                "sf_target": sf_t,
                "feasible_seeds": 0,
                "total_seeds": len(seeds),
                "feasible": False,
            }
            sf_sweep_results.append(entry)
            print(f"  SF={sf_t:4.2f}: INFEASIBLE (0/{len(seeds)} seeds)", flush=True)
            continue

        b = max(ok_runs, key=lambda r: r[5])
        W_b = G_body + 3.0 * b[3]
        if base_G0_surr is None:
            base_G0_surr, base_W_surr, base_eta_surr = b[3], W_b, b[5]
        entry = {
            "sf_target": sf_t,
            "feasible_seeds": len(ok_runs),
            "total_seeds": len(seeds),
            "feasible": True,
            "best_x": [float(v) for v in b[1]],
            "Fm_N": float(b[2]),
            "G0_N": float(b[3]),
            "W_N": float(W_b),
            "Fd_N": float(b[4]),
            "eta": float(b[5]),
            "sf_eff": float(b[6]),
            "delta_G0_pct": 100.0 * (b[3] - base_G0_surr) / base_G0_surr,
            "delta_W_pct": 100.0 * (W_b - base_W_surr) / base_W_surr,
            "delta_eta_pct": 100.0 * (b[5] - base_eta_surr) / base_eta_surr,
            "std_eta": float(np.std([r[5] for r in ok_runs])),
        }
        sf_sweep_results.append(entry)
        print(
            f"  SF={sf_t:4.2f}: {len(ok_runs)}/{len(seeds)} feas | "
            f"x=({b[1][0]:.2f}, {b[1][1]:.2f}, {b[1][2]:.2f}, {b[1][3]:.2f}) | "
            f"Fm={b[2]:.2f} N | G0={b[3]:.3f} N ({entry['delta_G0_pct']:+.2f}%) | "
            f"W={W_b:.2f} N ({entry['delta_W_pct']:+.2f}%) | eta={b[5]:.3f} ({entry['delta_eta_pct']:+.2f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Everyday non-worst-case operating effective SF at x*
    # ------------------------------------------------------------------
    x_star_rounded = np.array([[5.65, 28.83, 3.00, 26.01]], dtype=np.float64)
    Fm_xstar_pred, G0_xstar_pred = predict_batch(x_star_rounded)
    alpha_xstar, _ = opt.solve_alpha_for_R(26.01)
    l1_factor = math.hypot(1.0, kappa)
    l1_over_l2 = l1_factor / kappa

    print("\n=== 3. Everyday Operating Regime Effective SF at x* ===", flush=True)
    operating_regimes = []
    for label, Fm_v, Gw_v, Rw_v in [
        (
            "Nominal surrogate baseline (unrounded 5-seed optimum)",
            sf_sweep_results[0]["Fm_N"],
            sf_sweep_results[0]["G0_N"],
            sf_sweep_results[0]["best_x"][3],
        ),
        (
            "Surrogate at rounded prototype x* = [5.65, 28.83, 3.00, 26.01]",
            float(Fm_xstar_pred[0]),
            float(G0_xstar_pred[0]),
            26.01,
        ),
        ("COMSOL FEM at x* (Table V)", 73.62, 1.92, 26.01),
        ("Prototype active weight (Table V)", 72.85, 1.87, 26.01),
        ("Prototype incl. PLA shell (Table VI)", 72.85, 2.02, 26.01),
    ]:
        alpha_v, _ = opt.solve_alpha_for_R(float(Rw_v))
        rad_denom_v = 1.0 + 2.0 * (math.cos(alpha_v) - mu_nom * math.sin(alpha_v))
        W_v = G_body + 3.0 * Gw_v
        Fd_worst = W_v * l1_factor / (3.0 * mu_nom)
        Fd_vert = W_v / (3.0 * mu_nom)
        Fd_inv = W_v / rad_denom_v
        Fd_rp200 = W_v * math.hypot(1.0, 1.0 + h_mm / 200.0) / (3.0 * mu_nom)
        Fd_rp300 = W_v * math.hypot(1.0, 1.0 + h_mm / 300.0) / (3.0 * mu_nom)
        row = {
            "baseline": label,
            "Rw_mm": float(Rw_v),
            "alpha_deg": math.degrees(alpha_v),
            "Fm_N": Fm_v,
            "G_wheel_N": Gw_v,
            "W_N": W_v,
            "sf_worst_case_eq9": Fm_v / Fd_worst,
            "sf_vertical_theta0": Fm_v / Fd_vert,
            "sf_horizontal_inverted_beta0": Fm_v / Fd_inv,
            "sf_rp200_mechanics_only": Fm_v / Fd_rp200,
            "sf_rp300_mechanics_only": Fm_v / Fd_rp300,
        }
        operating_regimes.append(row)
        print(
            f"  {label:62s} | worst={row['sf_worst_case_eq9']:.3f} | "
            f"vert={row['sf_vertical_theta0']:.3f} | inv={row['sf_horizontal_inverted_beta0']:.3f} | "
            f"Rp200={row['sf_rp200_mechanics_only']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Prototype-anchored joint adverse scenario verification
    # ------------------------------------------------------------------
    Fm_proto = 72.85
    G_tot_proto = 2.02
    W_proto = G_body + 3.0 * G_tot_proto  # 25.68 N
    Fd_proto = W_proto * l1_factor / (3.0 * mu_nom)
    sf_proto = Fm_proto / Fd_proto  # 1.4778

    ripple_drop_vs_mean = 1.0 - 72.78 / 73.58  # 1.087%
    cycle_scatter = 0.70 / 73.24  # 0.956%
    dyn_trans_env = 0.05  # 5.0% envelope from Response 1.7 (a_t <= 0.49 m/s^2)
    # Order-of-magnitude conservative scenario assumption: treat the outward
    # centrifugal load (~0.458 N at 0.10 m/s on Rp=100 mm) as an equivalent
    # fractional reduction (~0.21%) of total tri-wheel magnetic adhesion (3*Fm).
    a_c_over_g = ((Rp_min + h_mm) * (0.10 ** 2)) / (9.81 * (Rp_min ** 2)) * 1000.0  # 1.784%
    centrifugal_load_N = W_proto * a_c_over_g
    centrifugal_frac_adhesion = centrifugal_load_N / (3.0 * Fm_proto)

    joint_scenarios = []
    print("\n=== 4. Prototype-Anchored Joint Adverse Scenario Verification ===", flush=True)
    print(
        f"  Baseline: fabricated prototype incl. PLA (Fm={Fm_proto:.2f} N, G_tot={G_tot_proto:.2f} N, "
        f"W={W_proto:.2f} N) -> SF_eff={sf_proto:.4f}",
        flush=True,
    )
    print(
        f"  Centrifugal at v_surf=0.10 m/s on Rp=100 mm: a_c/g={100*a_c_over_g:.3f}%, "
        f"load={centrifugal_load_N:.3f} N ({100*centrifugal_frac_adhesion:.2f}% of 3*Fm)",
        flush=True,
    )
    for tag, mu_val in [("1-sigma (mu=0.333)", 0.333), ("2-sigma (mu=0.313)", 0.313)]:
        cap_fac = (1.0 - ripple_drop_vs_mean) * (1.0 - cycle_scatter) * (1.0 - centrifugal_frac_adhesion)
        dem_fac = (1.0 + dyn_trans_env) * (mu_nom / mu_val)
        sf_rem = sf_proto * cap_fac / dem_fac
        sf_rem_extra3 = sf_rem * (1.0 - 0.03)
        entry = {
            "friction_case": tag,
            "mu_value": mu_val,
            "friction_demand_increase_pct": 100.0 * (mu_nom / mu_val - 1.0),
            "sf_rem_prototype_anchored": sf_rem,
            "sf_rem_with_extra_3pct_batch_tol": sf_rem_extra3,
        }
        joint_scenarios.append(entry)
        print(
            f"  {tag:20s}: SF_rem={sf_rem:.3f} (with extra 3% batch tol: {sf_rem_extra3:.3f})",
            flush=True,
        )

    mu_crit_proto_only = mu_nom / sf_proto
    mu_crit_proto_joint = (
        mu_nom
        * (1.0 + dyn_trans_env)
        / (sf_proto * (1.0 - ripple_drop_vs_mean) * (1.0 - cycle_scatter) * (1.0 - centrifugal_frac_adhesion))
    )
    print(
        f"  Critical friction threshold: proto alone mu_crit={mu_crit_proto_only:.3f}; "
        f"joint operational perturbations mu_crit={mu_crit_proto_joint:.3f}",
        flush=True,
    )

    payload = {
        "checkpoint": "runs/ft_transformer_plus/model.pt",
        "mechanics_constants": {
            "G_body_N": G_body,
            "mu_nom": mu_nom,
            "h_mm": h_mm,
            "Rp_min_mm": Rp_min,
            "kappa": kappa,
            "l1_envelope_factor": l1_factor,
            "l1_over_l2_lumped_ratio": l1_over_l2,
            "alpha_at_xstar_deg": math.degrees(alpha_xstar),
        },
        "comsol_5490_sf_distribution": {
            "n_samples": int(len(df)),
            "sf_min": float(SF_csv.min()),
            "sf_median": float(np.median(SF_csv)),
            "sf_max": float(SF_csv.max()),
            "sf_max_sample": {
                "d": float(row_max_sf["d"]),
                "w": float(row_max_sf["w"]),
                "n1": float(row_max_sf["n1"]),
                "R": float(row_max_sf["R"]),
                "Fm_N": float(row_max_sf["Fy_N"]),
                "G0_N": float(row_max_sf["G_N"]),
                "eta": float(row_max_sf["Fy_over_G"]),
                "Fd_N": float(row_max_sf["Fd_N"]),
                "SF": float(row_max_sf["SF"]),
            },
            "thresholds": comsol_thresholds,
        },
        "surrogate_gade_max_sf": max_sf_summary,
        "surrogate_gade_sf_sweep": sf_sweep_results,
        "everyday_operating_regimes": operating_regimes,
        "prototype_anchored_joint_scenario": {
            "baseline_Fm_N": Fm_proto,
            "baseline_G_tot_N": G_tot_proto,
            "baseline_W_N": W_proto,
            "baseline_Fd_N": Fd_proto,
            "baseline_SF_eff": sf_proto,
            "ripple_trough_vs_mean_pct": 100.0 * ripple_drop_vs_mean,
            "cycle_50_scatter_pct": 100.0 * cycle_scatter,
            "dynamic_trans_envelope_pct": 100.0 * dyn_trans_env,
            "centrifugal_a_c_over_g_pct": 100.0 * a_c_over_g,
            "centrifugal_load_N": centrifugal_load_N,
            "centrifugal_frac_adhesion_pct": 100.0 * centrifugal_frac_adhesion,
            "scenarios": joint_scenarios,
            "mu_crit_proto_alone": mu_crit_proto_only,
            "mu_crit_proto_joint": mu_crit_proto_joint,
        },
    }

    out_json = out_dir / "results_safety_factor_margin.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved structured results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
