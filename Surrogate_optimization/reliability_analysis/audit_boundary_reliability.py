# -*- coding: utf-8 -*-
"""Constraint-boundary surrogate reliability audit and buffered GA--DE verification.

Evaluates the deployed FT-Transformer optimization checkpoint
(``runs/ft_transformer_plus/model.pt``) on its held-out COMSOL test set
(75/15/10 split matching ``config.txt``, ``N_test = 550``):
1. Boundary-subset regression error and unsafe over-prediction quantiles;
2. Binary feasibility-classification accuracy (full test set and in-band
   ``|m| <= 5 N``) across optional safety buffers ``Delta_sur``;
3. 5-seed batched hybrid GA--DE re-optimization (enforcing the coupled radial
   constraint ``Rw - d >= 10 mm`` with vectorized DE/GA evaluation) under
   ``Delta_sur in {0, 1.00, 1.34, 2.00} N``;
4. Realized safety margins at the fabricated optimum ``x*`` (live surrogate
   inference at ``[5.65, 28.83, 3.00, 26.01]`` alongside COMSOL and measured values).

Saves structured outputs to ``results_boundary_reliability.json``.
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

    # Exact split matching runs/ft_transformer_plus/config.txt (val=0.15, test=0.10, seed=45)
    X_tr, X_tmp, Y_tr, Y_tmp = train_test_split(
        X, Y, test_size=0.25, random_state=45, shuffle=True
    )
    X_va, X_te, Y_va, Y_te = train_test_split(
        X_tmp, Y_tmp, test_size=0.10 / 0.25, random_state=45, shuffle=True
    )

    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(Y_tr)
    model = opt.load_model(str(SURR_DIR / "runs" / "ft_transformer_plus"), "model.pt", "gelu")
    model.eval()

    lo = np.array([3.0, 10.0, 0.33, 20.0], dtype=np.float64)
    hi = np.array([20.0, 35.0, 3.0, 30.0], dtype=np.float64)
    span = hi - lo
    k1 = math.hypot(1.0, 1.75) / (3.0 * 0.35)
    G_body = 2.0 * 9.81

    @torch.no_grad()
    def predict_batch(X_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = sx.transform(np.asarray(X_in, dtype=np.float32)).astype(np.float32)
        ys = model(torch.tensor(xs, dtype=torch.float32, device=opt.device)).cpu().numpy()[:, :3]
        yp = sy.inverse_transform(ys).astype(np.float64)
        return yp[:, 0], yp[:, 1]

    def calc_fd(G_arr: np.ndarray, R_arr: np.ndarray) -> np.ndarray:
        alphas = np.array([opt.solve_alpha_for_R(float(r))[0] for r in R_arr], dtype=np.float64)
        return opt.required_Fy_min(G_arr, alphas)

    # ------------------------------------------------------------------
    # 1. Constraint-boundary error audit on held-out test set (N = 550)
    # ------------------------------------------------------------------
    Fm_hat, G0_hat = predict_batch(X_te)
    Fm_true = Y_te[:, 0].astype(np.float64)
    G0_true = Y_te[:, 1].astype(np.float64)

    Fd_true = calc_fd(G0_true, X_te[:, 3])
    Fd_hat = calc_fd(G0_hat, X_te[:, 3])
    m_true = Fm_true - 1.5 * Fd_true
    m_hat = Fm_hat - 1.5 * Fd_hat
    eF = Fm_hat - Fm_true  # > 0: unsafe over-prediction
    em = m_hat - m_true    # > 0: unsafe margin over-estimation

    x_star = np.array([[5.65, 28.83, 3.00, 26.01]], dtype=np.float64)
    dist_te = np.linalg.norm((X_te - x_star) / span, axis=1)
    nn10_mask = np.isin(np.arange(len(X_te)), np.argsort(dist_te)[:10])

    subsets = [
        ("Full held-out test set", np.ones(len(X_te), dtype=bool)),
        ("True boundary |m| <= 10 N", np.abs(m_true) <= 10.0),
        ("True boundary |m| <= 5 N", np.abs(m_true) <= 5.0),
        ("Predicted boundary |m_hat| <= 5 N", np.abs(m_hat) <= 5.0),
        ("10 nearest test points to x*", nn10_mask),
    ]

    print("=== 1. Boundary Error Audit (N_test = 550) ===", flush=True)
    boundary_audit = []
    for label, mask in subsets:
        ef = eF[mask]
        emm = em[mask]
        ft = Fm_true[mask]
        row = {
            "subset": label,
            "n": int(np.sum(mask)),
            "rmse_N": float(np.sqrt(np.mean(ef ** 2))),
            "mae_N": float(np.mean(np.abs(ef))),
            "mre_pct": float(100.0 * np.mean(np.abs(ef) / ft)),
            "bias_N": float(np.mean(ef)),
            "q95_over_F_N": float(np.quantile(ef, 0.95)),
            "max_over_F_N": float(np.max(ef)),
            "q95_over_m_N": float(np.quantile(emm, 0.95)),
            "max_over_m_N": float(np.max(emm)),
        }
        boundary_audit.append(row)
        print(
            f"  {label:34s} | n={row['n']:3d} | RMSE={row['rmse_N']:.3f} | "
            f"MAE={row['mae_N']:.3f} | MRE={row['mre_pct']:.2f}% | "
            f"bias={row['bias_N']:+.3f} | q95={row['q95_over_F_N']:+.3f}/{row['q95_over_m_N']:+.3f} | "
            f"max={row['max_over_F_N']:+.3f}/{row['max_over_m_N']:+.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Feasibility classification trade-off vs. buffer Delta_sur
    # ------------------------------------------------------------------
    print("\n=== 2. Feasibility Classification vs. Buffer Delta_sur ===", flush=True)
    true_feas = m_true >= 0.0
    band5 = np.abs(m_true) <= 5.0
    classification_results = []
    for buf in [0.00, 0.50, 1.00, 1.34, 2.00]:
        pred_feas = m_hat >= buf
        tp = int(np.sum(true_feas & pred_feas))
        tn = int(np.sum((~true_feas) & (~pred_feas)))
        fp = int(np.sum((~true_feas) & pred_feas))
        fn = int(np.sum(true_feas & (~pred_feas)))
        acc = 100.0 * (tp + tn) / len(X_te)
        max_shortfall = float(np.max(-m_true[(~true_feas) & pred_feas])) if fp > 0 else 0.0
        min_sf = (
            float(np.min(Fm_true[(~true_feas) & pred_feas] / Fd_true[(~true_feas) & pred_feas]))
            if fp > 0
            else 1.5
        )
        fp_b5 = int(np.sum(band5 & (~true_feas) & pred_feas))
        fn_b5 = int(np.sum(band5 & true_feas & (~pred_feas)))
        acc_b5 = 100.0 * float(np.sum(band5 & (true_feas == pred_feas))) / float(np.sum(band5))
        entry = {
            "delta_sur_N": buf,
            "acc_all_pct": acc,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fp_all_pct": 100.0 * fp / len(X_te),
            "fn": fn,
            "fn_all_pct": 100.0 * fn / len(X_te),
            "max_shortfall_N": max_shortfall,
            "min_sf_eff": min_sf,
            "band5_n": int(np.sum(band5)),
            "band5_acc_pct": acc_b5,
            "band5_fp": fp_b5,
            "band5_fp_pct": 100.0 * fp_b5 / float(np.sum(band5)),
            "band5_fn": fn_b5,
        }
        classification_results.append(entry)
        print(
            f"  Delta={buf:4.2f} N | All: Acc={acc:6.2f}%, FP={fp} ({entry['fp_all_pct']:.2f}%), "
            f"FN={fn} ({entry['fn_all_pct']:.2f}%) | Band5(n=70): Acc={acc_b5:6.2f}%, "
            f"FP={fp_b5} ({entry['band5_fp_pct']:.2f}%) | max_shortfall={max_shortfall:.3f} N",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. 5-seed hybrid GA--DE re-optimization under safety buffers
    # ------------------------------------------------------------------
    def eval_batch(X_in: np.ndarray, delta_sur: float):
        Fm, G0 = predict_batch(X_in)
        Fd = (G_body + 3.0 * G0) * k1
        viol = np.maximum(0.0, 1.5 * Fd + delta_sur - Fm) + 1000.0 * np.maximum(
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

    def batch_repair(children, parents, c_viol, p_viol, delta_sur):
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
            _, _, _, v_flat, _ = eval_batch(flat, delta_sur)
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
            _, _, _, v_flat, _ = eval_batch(flat, delta_sur)
            v_mat = v_flat.reshape(len(ip_idx), 10)
            for i_row, idx in enumerate(ip_idx):
                ok = np.where(v_mat[i_row] <= 1e-12)[0]
                if len(ok):
                    out[idx] = flat[i_row * 10 + ok[0]]
        return out

    def run_gade(delta_sur: float, seed: int):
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
            Fm, G0, Fd, viol, eta = eval_batch(pop, delta_sur)
            feas = np.where((G0 > 0.0) & (viol <= 1e-12))[0]
            if len(feas):
                j = feas[np.argmax(eta[feas])]
                if best is None or eta[j] > best[0]:
                    best = (float(eta[j]), pop[j].copy(), float(Fm[j]), float(G0[j]), float(Fd[j]))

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
            t_Fm, t_G0, t_Fd, t_viol, t_eta = eval_batch(trials, delta_sur)
            trials = batch_repair(trials, pop[de_idx], t_viol, viol[de_idx], delta_sur)
            t_Fm, t_G0, t_Fd, t_viol, t_eta = eval_batch(trials, delta_sur)
            for k, idx in enumerate(de_idx):
                fc = (t_G0[k] > 0) and (t_viol[k] <= eps)
                fi = (G0[idx] > 0) and (viol[idx] <= eps)
                win = (
                    (fc and not fi)
                    or (fc and fi and t_eta[k] > eta[idx])
                    or ((not fc) and (not fi) and t_viol[k] < viol[idx])
                )
                if win:
                    pop[idx] = trials[k]
                    Fm[idx], G0[idx], Fd[idx], viol[idx], eta[idx] = (
                        t_Fm[k],
                        t_G0[k],
                        t_Fd[k],
                        t_viol[k],
                        t_eta[k],
                    )

            order = sorted(
                range(pop_size),
                key=lambda i: (1, eta[i]) if (G0[i] > 0 and viol[i] <= eps) else (0, -viol[i]),
                reverse=True,
            )
            elites = pop[order[:2]].copy()
            children, parents, p_viols = [], [], []

            def pick():
                a, b = np.random.choice(pop_size, size=2, replace=False)
                fa = (G0[a] > 0) and (viol[a] <= eps)
                fb = (G0[b] > 0) and (viol[b] <= eps)
                win_a = (
                    (fa and not fb)
                    or (fa and fb and eta[a] > eta[b])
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
            parents = np.asarray(parents)
            p_viols = np.asarray(p_viols)
            _, _, _, cv, _ = eval_batch(children, delta_sur)
            children = batch_repair(children, parents, cv, p_viols, delta_sur)
            pop = np.vstack([elites, children])

        Fm, G0, Fd, viol, eta = eval_batch(pop, delta_sur)
        feas = np.where((G0 > 0.0) & (viol <= 1e-12))[0]
        if len(feas):
            j = feas[np.argmax(eta[feas])]
            if best is None or eta[j] > best[0]:
                best = (float(eta[j]), pop[j].copy(), float(Fm[j]), float(G0[j]), float(Fd[j]))
        return best

    print("\n=== 3. 5-Seed Buffered GA--DE Re-Optimization ===", flush=True)
    seeds = [2025, 2026, 2027, 2028, 2029]
    buffered_opt_results = []
    base_eta = base_G0 = None
    for ds in [0.00, 1.00, 1.34, 2.00]:
        runs = [run_gade(ds, s) for s in seeds]
        etas = [r[0] for r in runs]
        eta_b, x_b, Fm_b, G0_b, Fd_b = max(runs, key=lambda r: r[0])
        if base_eta is None:
            base_eta, base_G0 = eta_b, G0_b
        row = {
            "delta_sur_N": ds,
            "feasible_seeds": len(runs),
            "total_seeds": len(seeds),
            "best_x": [float(v) for v in x_b],
            "Fm_N": float(Fm_b),
            "G0_N": float(G0_b),
            "Fd_N": float(Fd_b),
            "eta": float(eta_b),
            "delta_eta_pct": float(100.0 * (eta_b - base_eta) / base_eta),
            "delta_G0_pct": float(100.0 * (G0_b - base_G0) / base_G0),
            "std_eta": float(np.std(etas)),
            "sf_eff": float(Fm_b / Fd_b),
        }
        buffered_opt_results.append(row)
        print(
            f"  Delta={ds:4.2f} N | x=({x_b[0]:.2f}, {x_b[1]:.2f}, {x_b[2]:.2f}, {x_b[3]:.2f}) | "
            f"Fm={Fm_b:.2f} N, G0={G0_b:.3f} N ({row['delta_G0_pct']:+.2f}%) | "
            f"eta={eta_b:.3f} ({row['delta_eta_pct']:+.2f}%, std={row['std_eta']:.4f}) | "
            f"SF_eff={row['sf_eff']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Realized safety margins at x* (live surrogate inference + FEM/exp)
    # ------------------------------------------------------------------
    Fm_star_pred, G0_star_pred = predict_batch(x_star)
    Fm_star_val, G0_star_val = float(Fm_star_pred[0]), float(G0_star_pred[0])
    base_opt = buffered_opt_results[0]
    x_star_checks = []
    for label, Fm_v, G0_v in [
        ("Surrogate (unrounded 5-seed baseline optimum)", base_opt["Fm_N"], base_opt["G0_N"]),
        ("Surrogate (rounded prototype x* = [5.65, 28.83, 3.00, 26.01])", Fm_star_val, G0_star_val),
        ("COMSOL FEM (Table V)", 73.62, 1.92),
        ("COMSOL FEM ripple trough (Fig. 10a)", 72.78, 1.92),
        ("Prototype active weight (Table V)", 72.85, 1.87),
        ("Prototype 50-cycle mean (active)", 73.24, 1.87),
        ("Prototype incl. PLA shell (Table VI)", 72.85, 2.02),
        ("Prototype 50-cycle mean (incl. PLA)", 73.24, 2.02),
    ]:
        W_v = G_body + 3.0 * G0_v
        Fd_v = W_v * k1
        x_star_checks.append(
            {
                "case": label,
                "Fm_N": Fm_v,
                "G_wheel_N": G0_v,
                "W_N": W_v,
                "Fd_N": Fd_v,
                "req_1p5Fd_N": 1.5 * Fd_v,
                "margin_N": Fm_v - 1.5 * Fd_v,
                "sf_eff": Fm_v / Fd_v,
            }
        )

    payload = {
        "checkpoint": "runs/ft_transformer_plus/model.pt",
        "split": {"train": len(X_tr), "val": len(X_va), "test": len(X_te), "seed": 45},
        "boundary_audit": boundary_audit,
        "feasibility_classification": classification_results,
        "buffered_gade_reoptimization": buffered_opt_results,
        "x_star_verification": x_star_checks,
    }
    out_json = out_dir / "results_boundary_reliability.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved structured results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
