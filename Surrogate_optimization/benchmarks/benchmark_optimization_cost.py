"""
Computational-cost benchmark for comparative design methods on the
5,490-sample Halbach magnetic wheel dataset:
1) Chebyshev polynomial surrogate fitting + Dung Beetle Optimizer (DBO)
   following Yang et al. (2024), and
2) One-factor-at-a-time (OFAT) parametric sweep evaluation counts and runtimes.
"""
import math
import time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.polynomial.chebyshev import chebvander

# Mechanics constants from Section III of the paper
G_BODY = 2.0 * 9.81
MU = 0.35
H_MM = 75.0
RP_MM = 100.0
L1_MM = 67.23
L2_MM = 39.56
L3_MM = 29.63
SF = 1.5
KAPPA = 1.0 + H_MM / RP_MM

LB = np.array([3.0, 10.0, 0.33, 20.0])
UB = np.array([20.0, 35.0, 3.00, 30.0])


def solve_alpha(rw_mm: float) -> float:
    """Solve L1/2 = (Rp + 2 Rw + L3) sin(a) - L2 cos(a) for a in (0, pi/2)."""
    A = RP_MM + 2.0 * rw_mm + L3_MM
    B = -L2_MM
    C = 0.5 * L1_MM
    R = math.hypot(A, B)
    phi = math.atan2(B, A)
    val = max(-1.0, min(1.0, C / R))
    return math.asin(val) - phi


def required_fm(rw_mm: float, g0_n: float) -> float:
    W = G_BODY + 3.0 * g0_n
    alpha = solve_alpha(rw_mm)
    t1 = W * math.sqrt(1.0 + KAPPA ** 2) / (3.0 * MU)
    t2 = W / (1.0 + 2.0 * (math.cos(alpha) - MU * math.sin(alpha)))
    return SF * max(t1, t2)


def cheb_design_matrix(X_norm: np.ndarray, degree: int, mode: str = "total") -> np.ndarray:
    """Build 4D Chebyshev basis matrix for X_norm in [-1, 1]^4."""
    V = [chebvander(X_norm[:, j], degree) for j in range(4)]
    cols = []
    for idx in product(range(degree + 1), repeat=4):
        if mode == "total" and sum(idx) > degree:
            continue
        col = V[0][:, idx[0]] * V[1][:, idx[1]] * V[2][:, idx[2]] * V[3][:, idx[3]]
        cols.append(col)
    return np.column_stack(cols)


def cheb_eval_single(x: np.ndarray, coef_fm: np.ndarray, coef_g0: np.ndarray,
                     degree: int, exps_arr: np.ndarray) -> tuple:
    xn = 2.0 * (x - LB) / (UB - LB) - 1.0
    T = np.ones((4, degree + 1))
    if degree >= 1:
        T[:, 1] = xn
    for k in range(2, degree + 1):
        T[:, k] = 2.0 * xn * T[:, k - 1] - T[:, k - 2]
    phi = T[0, exps_arr[:, 0]] * T[1, exps_arr[:, 1]] * T[2, exps_arr[:, 2]] * T[3, exps_arr[:, 3]]
    return float(phi @ coef_fm), float(phi @ coef_g0)


def run_dbo_single(coef_fm, coef_g0, degree, exps_arr, seed=0, pop_size=100, max_iter=80):
    """Standard Dung Beetle Optimizer (DBO) with penalty constraint handling (Yang et al., 2024)."""
    rng = np.random.default_rng(seed)

    def clip_feas(x):
        x = np.clip(x, LB, UB)
        if x[3] - x[0] < 10.0:
            x[0] = max(LB[0], x[3] - 10.0)
        return x

    def fitness(x):
        fm, g0 = cheb_eval_single(x, coef_fm, coef_g0, degree, exps_arr)
        req = required_fm(x[3], g0)
        viol = max(0.0, req - fm)
        return g0 + 100.0 * viol, fm, g0, viol

    X = np.empty((pop_size, 4))
    fit = np.empty(pop_size)
    for i in range(pop_size):
        X[i] = clip_feas(LB + rng.random(4) * (UB - LB))
        fit[i] = fitness(X[i])[0]

    pX = X.copy()
    pFit = fit.copy()
    best_idx = int(np.argmin(pFit))
    bestX = pX[best_idx].copy()
    bestF = float(pFit[best_idx])

    pNum = int(0.2 * pop_size)
    bNum = int(0.4 * pop_size)
    sNum = int(0.65 * pop_size)

    for t in range(max_iter):
        R_dec = 1.0 - t / float(max_iter)
        worstX = pX[int(np.argmax(pFit))]
        bestXX = pX[int(np.argmin(pFit))]

        for i in range(pNum):
            if rng.random() < 0.9:
                a = 1.0 if rng.random() > 0.1 else -1.0
                X[i] = pX[i] + 0.3 * np.abs(pX[i] - worstX) + a * 0.1 * (pX[i] - X[i])
            else:
                theta = rng.choice([0.0, math.pi / 2.0, math.pi])
                if theta != math.pi / 2.0:
                    X[i] = pX[i] + math.tan(theta) * np.abs(pX[i] - X[i])
            X[i] = clip_feas(X[i])

        Lb_star = np.maximum(bestXX * (1.0 - R_dec), LB)
        Ub_star = np.minimum(bestXX * (1.0 + R_dec), UB)
        for i in range(pNum, bNum):
            X[i] = bestXX + rng.random(4) * (pX[i] - Lb_star) + rng.random(4) * (pX[i] - Ub_star)
            X[i] = clip_feas(X[i])

        Lb_b = np.maximum(bestX * (1.0 - R_dec), LB)
        Ub_b = np.minimum(bestX * (1.0 + R_dec), UB)
        for i in range(bNum, sNum):
            X[i] = pX[i] + rng.normal(0.0, 1.0, 4) * (pX[i] - Lb_b) + rng.random(4) * (pX[i] - Ub_b)
            X[i] = clip_feas(X[i])

        for i in range(sNum, pop_size):
            X[i] = bestX + rng.normal(0.0, 1.0, 4) * 0.5 * (np.abs(pX[i] - bestXX) + np.abs(pX[i] - bestX))
            X[i] = clip_feas(X[i])

        for i in range(pop_size):
            f_val = fitness(X[i])[0]
            if f_val < pFit[i]:
                pFit[i] = f_val
                pX[i] = X[i].copy()
                if f_val < bestF:
                    bestF = f_val
                    bestX = X[i].copy()

    return bestX, bestF


def main():
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir.parent / "data" / "lhs_dynamic_incremental-2mm_filtered.csv"
    df = pd.read_csv(csv_path)
    X_all = df[["d", "w", "n1", "R"]].to_numpy(dtype=float)
    y_fm = df["Fy_N"].to_numpy(dtype=float)
    y_g0 = df["G_N"].to_numpy(dtype=float)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    n_train = int(0.8 * len(df))
    n_val = int(0.1 * len(df))
    tr_idx = perm[:n_train]
    te_idx = perm[n_train + n_val:]

    X_norm = 2.0 * (X_all - LB) / (UB - LB) - 1.0

    print(f"Dataset size: {len(df)} (train={len(tr_idx)}, test={len(te_idx)})")
    for deg, mode in [(3, "total"), (4, "total"), (5, "total"), (3, "tensor")]:
        t0 = time.perf_counter()
        Phi_tr = cheb_design_matrix(X_norm[tr_idx], deg, mode)
        coef_fm, _, _, _ = np.linalg.lstsq(Phi_tr, y_fm[tr_idx], rcond=None)
        coef_g0, _, _, _ = np.linalg.lstsq(Phi_tr, y_g0[tr_idx], rcond=None)
        t_fit = time.perf_counter() - t0

        Phi_te = cheb_design_matrix(X_norm[te_idx], deg, mode)
        pred_fm = Phi_te @ coef_fm
        pred_g0 = Phi_te @ coef_g0
        rmse_fm = math.sqrt(np.mean((pred_fm - y_fm[te_idx]) ** 2))
        rmse_g0 = math.sqrt(np.mean((pred_g0 - y_g0[te_idx]) ** 2))
        print(
            f"Chebyshev ({mode}, deg={deg}, n_terms={Phi_tr.shape[1]}): "
            f"fit={t_fit*1000:.2f} ms, test RMSE_Fm={rmse_fm:.3f} N, RMSE_G0={rmse_g0:.4f} N"
        )

    for deg, mode in [(4, "total"), (3, "tensor")]:
        exps_arr = np.array(
            [idx for idx in product(range(deg + 1), repeat=4) if not (mode == "total" and sum(idx) > deg)],
            dtype=int,
        )
        Phi_tr = cheb_design_matrix(X_norm[tr_idx], deg, mode)
        coef_fm, _, _, _ = np.linalg.lstsq(Phi_tr, y_fm[tr_idx], rcond=None)
        coef_g0, _, _, _ = np.linalg.lstsq(Phi_tr, y_g0[tr_idx], rcond=None)

        times = []
        for s in range(10):
            t0 = time.perf_counter()
            run_dbo_single(coef_fm, coef_g0, deg, exps_arr, seed=s, pop_size=100, max_iter=80)
            times.append(time.perf_counter() - t0)
        print(
            f"DBO 10-run avg ({mode}, deg={deg}, 8000 evals): "
            f"{np.mean(times):.3f} +/- {np.std(times):.3f} s"
        )

    grid_d = np.arange(3.0, 20.0 + 1e-9, 0.5)
    grid_w = np.arange(10.0, 35.0 + 1e-9, 1.0)
    grid_n1 = np.arange(0.33, 3.00 + 1e-9, 0.1)
    grid_R = np.arange(20.0, 30.0 + 1e-9, 0.5)
    n_ofat = len(grid_d) + len(grid_w) + len(grid_n1) + len(grid_R)
    print(
        f"OFAT Parametric Sweep (fine grid): {n_ofat} evals -> "
        f"surrogate ~{n_ofat*0.00028:.3f} s, direct FEM ~{n_ofat*17.64/3600:.2f} h"
    )
    n_ofat_coarse = 18 + 26 + 28 + 11
    print(
        f"OFAT Parametric Sweep (1mm/0.1 grid): {n_ofat_coarse} evals -> "
        f"surrogate ~{n_ofat_coarse*0.00028:.3f} s, direct FEM ~{n_ofat_coarse*17.64/3600:.2f} h"
    )


if __name__ == "__main__":
    main()
