"""
Benchmark conventional engineering surrogate models (GPR/Kriging, RBF, MLP)
on the 5,490-sample Halbach magnetic wheel dataset under the 80/10/10
train/validation/test protocol with validation-only hyperparameter tuning.
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF as SKRBF, WhiteKernel, ConstantKernel


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mre = float(100.0 * np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-12)))
    return {"rmse": rmse, "mae": mae, "mre_pct": mre}


def bounded_lbfgs(maxiter: int = 12, maxfun: int = 25):
    def _opt(obj_func, initial_theta, bounds):
        res = minimize(
            obj_func,
            initial_theta,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "maxfun": maxfun},
        )
        return res.x, res.fun
    return _opt


def main():
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir.parent / "data" / "lhs_dynamic_incremental-2mm_filtered.csv"
    df = pd.read_csv(csv_path)

    X = df[["d", "w", "n1", "R"]].to_numpy(dtype=np.float64)
    Y = df[["Fy_N", "G_N"]].to_numpy(dtype=np.float64)

    # Fixed 80/10/10 split matching the main FT-Transformer benchmark protocol (seed=45)
    seed = 45
    X_train, X_tmp, Y_train, Y_tmp = train_test_split(
        X, Y, test_size=0.2, random_state=seed, shuffle=True
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_tmp, Y_tmp, test_size=0.5, random_state=seed, shuffle=True
    )

    # Fit scalers strictly on the training set
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(Y_train)

    X_tr_s = x_scaler.transform(X_train)
    X_va_s = x_scaler.transform(X_val)
    X_te_s = x_scaler.transform(X_test)
    Y_tr_s = y_scaler.transform(Y_train)
    Y_va_s = y_scaler.transform(Y_val)

    X_bench = X_te_s[:500].copy()
    x_star = np.array([[5.65, 28.83, 3.00, 26.01]], dtype=np.float64)
    x_star_s = x_scaler.transform(x_star)

    print(f"Split sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}", flush=True)
    results = {}

    # ------------------------------------------------------------------
    # 1. RBF (Radial Basis Function) - tuned strictly on validation set
    # ------------------------------------------------------------------
    print("\n--- 1. Tuning RBF (validation set only) ---", flush=True)
    rbf_candidates = []
    for kernel in ["thin_plate_spline", "cubic", "quintic", "multiquadric"]:
        for smoothing in [0.0, 1e-4, 1e-3, 1e-2, 5e-2]:
            kwargs = {"kernel": kernel, "smoothing": smoothing}
            if kernel == "multiquadric":
                kwargs["epsilon"] = 1.0
            try:
                model = RBFInterpolator(X_tr_s, Y_tr_s, **kwargs)
                pred_va_s = model(X_va_s)
                val_score = float(np.sqrt(np.mean((pred_va_s - Y_va_s) ** 2)))
                pred_va = y_scaler.inverse_transform(pred_va_s)
                m_fm = compute_metrics(Y_val[:, 0], pred_va[:, 0])
                m_g0 = compute_metrics(Y_val[:, 1], pred_va[:, 1])
                rbf_candidates.append((val_score, kwargs, m_fm, m_g0))
                print(
                    f"  RBF {kernel:17s} smooth={smoothing:<6g} | "
                    f"val_Fm_RMSE={m_fm['rmse']:.4f}, val_G0_RMSE={m_g0['rmse']:.5f}",
                    flush=True,
                )
            except Exception as e:
                print(f"  RBF {kwargs} failed: {e}", flush=True)

    rbf_candidates.sort(key=lambda t: t[0])
    _, best_rbf_cfg, _, _ = rbf_candidates[0]
    print(f"Best RBF on val: {best_rbf_cfg}", flush=True)

    t0 = time.perf_counter()
    rbf_model = RBFInterpolator(X_tr_s, Y_tr_s, **best_rbf_cfg)
    t_rbf_fit = time.perf_counter() - t0

    _ = rbf_model(X_bench)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = y_scaler.inverse_transform(rbf_model(X_bench))
    t_rbf_inf500 = (time.perf_counter() - t0) / 10.0

    pred_te_rbf = y_scaler.inverse_transform(rbf_model(X_te_s))
    rbf_te_fm = compute_metrics(Y_test[:, 0], pred_te_rbf[:, 0])
    rbf_te_g0 = compute_metrics(Y_test[:, 1], pred_te_rbf[:, 1])
    p_star_rbf = y_scaler.inverse_transform(rbf_model(x_star_s))[0]
    print(
        f"RBF Test: Fm={rbf_te_fm} | G0={rbf_te_g0} | "
        f"x*=(Fm={p_star_rbf[0]:.2f}, G0={p_star_rbf[1]:.3f}) | "
        f"fit={t_rbf_fit:.3f}s | inf500={t_rbf_inf500*1000:.2f}ms",
        flush=True,
    )
    results["RBF"] = {
        "config": best_rbf_cfg,
        "test_Fm": rbf_te_fm,
        "test_G0": rbf_te_g0,
        "x_star_pred": {"Fm": float(p_star_rbf[0]), "G0": float(p_star_rbf[1])},
        "fit_s": t_rbf_fit,
        "inf500_s": t_rbf_inf500,
    }

    # ------------------------------------------------------------------
    # 2. Standard MLP - tuned strictly on validation set
    # ------------------------------------------------------------------
    print("\n--- 2. Tuning Standard MLP (validation set only) ---", flush=True)
    mlp_candidates = []
    for hidden in [(64, 64), (128, 128), (128, 128, 64), (256, 128, 64)]:
        for act in ["relu", "tanh"]:
            cfg = {
                "hidden_layer_sizes": hidden,
                "activation": act,
                "alpha": 1e-4,
                "solver": "adam",
                "learning_rate_init": 1e-3,
                "batch_size": 128,
                "max_iter": 500,
                "early_stopping": False,
                "n_iter_no_change": 25,
                "tol": 1e-6,
                "random_state": seed,
            }
            model = MLPRegressor(**cfg)
            model.fit(X_tr_s, Y_tr_s)
            pred_va_s = model.predict(X_va_s)
            val_score = float(np.sqrt(np.mean((pred_va_s - Y_va_s) ** 2)))
            pred_va = y_scaler.inverse_transform(pred_va_s)
            m_fm = compute_metrics(Y_val[:, 0], pred_va[:, 0])
            m_g0 = compute_metrics(Y_val[:, 1], pred_va[:, 1])
            mlp_candidates.append((val_score, cfg, m_fm, m_g0))
            print(
                f"  MLP {str(hidden):15s} {act:4s} | "
                f"val_Fm_RMSE={m_fm['rmse']:.4f}, val_G0_RMSE={m_g0['rmse']:.5f}",
                flush=True,
            )

    mlp_candidates.sort(key=lambda t: t[0])
    _, best_mlp_cfg, _, _ = mlp_candidates[0]
    print(
        f"Best MLP on val: hidden={best_mlp_cfg['hidden_layer_sizes']}, "
        f"act={best_mlp_cfg['activation']}",
        flush=True,
    )

    t0 = time.perf_counter()
    mlp_model = MLPRegressor(**best_mlp_cfg)
    mlp_model.fit(X_tr_s, Y_tr_s)
    t_mlp_fit = time.perf_counter() - t0

    _ = mlp_model.predict(X_bench)
    t0 = time.perf_counter()
    for _ in range(20):
        _ = y_scaler.inverse_transform(mlp_model.predict(X_bench))
    t_mlp_inf500 = (time.perf_counter() - t0) / 20.0

    pred_te_mlp = y_scaler.inverse_transform(mlp_model.predict(X_te_s))
    mlp_te_fm = compute_metrics(Y_test[:, 0], pred_te_mlp[:, 0])
    mlp_te_g0 = compute_metrics(Y_test[:, 1], pred_te_mlp[:, 1])
    p_star_mlp = y_scaler.inverse_transform(mlp_model.predict(x_star_s))[0]
    print(
        f"MLP Test: Fm={mlp_te_fm} | G0={mlp_te_g0} | "
        f"x*=(Fm={p_star_mlp[0]:.2f}, G0={p_star_mlp[1]:.3f}) | "
        f"fit={t_mlp_fit:.3f}s | inf500={t_mlp_inf500*1000:.2f}ms",
        flush=True,
    )
    results["MLP"] = {
        "config": {k: str(v) for k, v in best_mlp_cfg.items()},
        "test_Fm": mlp_te_fm,
        "test_G0": mlp_te_g0,
        "x_star_pred": {"Fm": float(p_star_mlp[0]), "G0": float(p_star_mlp[1])},
        "fit_s": t_mlp_fit,
        "inf500_s": t_mlp_inf500,
    }

    # ------------------------------------------------------------------
    # 3. GPR / Kriging - kernel selected on validation set, exact full-set fit
    # ------------------------------------------------------------------
    print("\n--- 3. Tuning GPR / Kriging ---", flush=True)
    sub_idx = np.random.default_rng(seed).choice(len(X_tr_s), size=1200, replace=False)
    kernel_defs = {
        "Matern52_ARD": (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(4), length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1))
        ),
        "RBF_ARD": (
            ConstantKernel(1.0, (1e-3, 1e3))
            * SKRBF(length_scale=np.ones(4), length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1))
        ),
    }
    best_gpr_kernels = {}
    t_sub_mle_total = 0.0
    for target_idx, target_name in enumerate(["Fm", "G0"]):
        best_kname = None
        best_kval = float("inf")
        best_fitted_kernel = None
        best_sub_time = 0.0
        for kname, kobj in kernel_defs.items():
            t0 = time.perf_counter()
            gp_sub = GaussianProcessRegressor(
                kernel=kobj, optimizer=bounded_lbfgs(30), n_restarts_optimizer=0, random_state=seed
            )
            gp_sub.fit(X_tr_s[sub_idx], Y_tr_s[sub_idx, target_idx])
            dt = time.perf_counter() - t0
            pred_va_1d = gp_sub.predict(X_va_s)
            val_rmse_s = float(np.sqrt(np.mean((pred_va_1d - Y_va_s[:, target_idx]) ** 2)))
            print(
                f"  GPR {target_name} {kname} (1200-pt MLE, {dt:.2f}s): "
                f"val_norm_RMSE={val_rmse_s:.5f} | {gp_sub.kernel_}",
                flush=True,
            )
            if val_rmse_s < best_kval:
                best_kval = val_rmse_s
                best_kname = kname
                best_fitted_kernel = gp_sub.kernel_
                best_sub_time = dt
        best_gpr_kernels[target_name] = (best_kname, best_fitted_kernel)
        t_sub_mle_total += best_sub_time

    gpr_models = {}
    t_gpr_chol_total = 0.0
    t_gpr_full_total = 0.0
    for target_idx, target_name in enumerate(["Fm", "G0"]):
        _, warm_kernel = best_gpr_kernels[target_name]
        t0 = time.perf_counter()
        gp_chol = GaussianProcessRegressor(kernel=warm_kernel, optimizer=None, random_state=seed)
        gp_chol.fit(X_tr_s, Y_tr_s[:, target_idx])
        t_chol = time.perf_counter() - t0
        t_gpr_chol_total += t_chol

        t0 = time.perf_counter()
        gp_full = GaussianProcessRegressor(
            kernel=warm_kernel, optimizer=bounded_lbfgs(10, 20), n_restarts_optimizer=0, random_state=seed
        )
        gp_full.fit(X_tr_s, Y_tr_s[:, target_idx])
        t_full = time.perf_counter() - t0
        t_gpr_full_total += t_full

        va_chol = float(np.sqrt(np.mean((gp_chol.predict(X_va_s) - Y_va_s[:, target_idx]) ** 2)))
        va_full = float(np.sqrt(np.mean((gp_full.predict(X_va_s) - Y_va_s[:, target_idx]) ** 2)))
        print(
            f"  GPR {target_name} full-train (4392): chol={t_chol:.2f}s (val={va_chol:.5f}), "
            f"full_MLE(10it)={t_full:.2f}s (val={va_full:.5f})",
            flush=True,
        )
        gpr_models[target_name] = gp_full if va_full <= va_chol else gp_chol

    pred_te_gpr_s = np.column_stack([
        gpr_models["Fm"].predict(X_te_s),
        gpr_models["G0"].predict(X_te_s),
    ])
    pred_te_gpr = y_scaler.inverse_transform(pred_te_gpr_s)
    gpr_te_fm = compute_metrics(Y_test[:, 0], pred_te_gpr[:, 0])
    gpr_te_g0 = compute_metrics(Y_test[:, 1], pred_te_gpr[:, 1])
    p_star_gpr = y_scaler.inverse_transform(
        np.array([[gpr_models["Fm"].predict(x_star_s)[0], gpr_models["G0"].predict(x_star_s)[0]]])
    )[0]

    _ = gpr_models["Fm"].predict(X_bench)
    t0 = time.perf_counter()
    for _ in range(5):
        p = np.column_stack([
            gpr_models["Fm"].predict(X_bench),
            gpr_models["G0"].predict(X_bench),
        ])
        _ = y_scaler.inverse_transform(p)
    t_gpr_inf500 = (time.perf_counter() - t0) / 5.0

    print(
        f"GPR Test: Fm={gpr_te_fm} | G0={gpr_te_g0} | "
        f"x*=(Fm={p_star_gpr[0]:.2f}, G0={p_star_gpr[1]:.3f}) | "
        f"subMLE+chol={t_sub_mle_total+t_gpr_chol_total:.2f}s | "
        f"full_MLE(10it)={t_gpr_full_total:.2f}s | inf500={t_gpr_inf500*1000:.2f}ms",
        flush=True,
    )
    results["GPR"] = {
        "kernels": {k: str(m.kernel_) for k, m in gpr_models.items()},
        "test_Fm": gpr_te_fm,
        "test_G0": gpr_te_g0,
        "x_star_pred": {"Fm": float(p_star_gpr[0]), "G0": float(p_star_gpr[1])},
        "fit_sub_mle_plus_chol_s": t_sub_mle_total + t_gpr_chol_total,
        "fit_full_mle_10it_s": t_gpr_full_total,
        "inf500_s": t_gpr_inf500,
    }

    out_path = base_dir / "results_conventional_surrogates.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
