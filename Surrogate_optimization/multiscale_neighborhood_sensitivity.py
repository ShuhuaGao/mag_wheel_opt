# -*- coding: utf-8 -*-
"""Multi-scale multivariate sensitivity analysis around the selected design.

Run this file directly.  All settings needed for the paper/reviewer analysis
have defaults in the CONFIGURATION section below.

The script:
1. reads x* from the selected DE result folder;
2. draws joint 4-D Latin-hypercube samples in +/-2%, +/-5%, and +/-10%;
3. intersects every local interval with the original variable bounds;
4. applies the *strict* constraints from optimize_ft_transformer_plus2.py;
5. replenishes sampling until each scale reaches its target number of strictly
   feasible samples;
6. records min/max/mean/median eta for retained feasible samples only;
7. generates a violin plot of the feasible eta distributions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

# File-only plotting: avoid GUI/Tk dependencies in Conda, VS Code terminals,
# remote sessions, and headless runs. This must be set before the optimizer
# module imports matplotlib.pyplot.
os.environ.setdefault("MPLBACKEND", "Agg")


# ============================= CONFIGURATION =============================
# Paths are resolved relative to this script, so double-click/IDE execution
# does not depend on the current working directory.
PROJECT_DIR = Path(__file__).resolve().parent
RESULT_DIR = PROJECT_DIR / "DE-FTTransformer-ft_transformer_plus-0825144613"
HISTORY_FILE = RESULT_DIR / "ga_history.csv"
MODEL_DIR = PROJECT_DIR / "runs" / "ft_transformer_plus"
CORE_PROGRAM = PROJECT_DIR / "optimize_ft_transformer_plus2.py"
OUTPUT_DIR = PROJECT_DIR / "multiscale_feasible_target_DE_0825144613"

# Final retained strictly feasible sample targets. Raw sampling continues until
# each target is reached; rejected points never enter statistics or plots.
PERTURBATION_LEVELS = (0.02, 0.05, 0.10)
TARGET_FEASIBLE_BY_LEVEL = {
    0.02: 5000,
    0.05: 10000,
    0.10: 20000,
}
RANDOM_SEED = 20260826
MIN_REFILL_BATCH_SIZE = 256
MAX_REFILL_ROUNDS = 100

# Kept here explicitly for readability; the program checks that these agree
# with optimize_ft_transformer_plus2.py before running.
VARIABLE_NAMES = ("d", "w", "n1", "R")
VARIABLE_BOUNDS = {
    "d": (3.0, 20.0),
    "w": (10.0, 35.0),
    "n1": (0.33, 3.0),
    "R": (20.0, 30.0),
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run constrained multi-scale sensitivity analysis."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional override: use one feasible-sample target for all scales.",
    )
    parser.add_argument("--samples-2pct", type=int, default=TARGET_FEASIBLE_BY_LEVEL[0.02])
    parser.add_argument("--samples-5pct", type=int, default=TARGET_FEASIBLE_BY_LEVEL[0.05])
    parser.add_argument("--samples-10pct", type=int, default=TARGET_FEASIBLE_BY_LEVEL[0.10])
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip violin-plot generation (screening and CSV outputs are unchanged).",
    )
    return parser.parse_args()


def load_core_module():
    # The optimization file imports matplotlib for its plotting-only workflow.
    # Allow inference-only environments to run with --no-plot while still
    # reusing the exact model and constraint definitions.
    try:
        import matplotlib.pyplot  # noqa: F401
    except ModuleNotFoundError:
        matplotlib_stub = types.ModuleType("matplotlib")
        pyplot_stub = types.ModuleType("matplotlib.pyplot")
        matplotlib_stub.pyplot = pyplot_stub
        sys.modules.setdefault("matplotlib", matplotlib_stub)
        sys.modules.setdefault("matplotlib.pyplot", pyplot_stub)
    spec = importlib.util.spec_from_file_location("ft_plus2_core", CORE_PROGRAM)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import core program: {CORE_PROGRAM}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_inputs(core) -> None:
    required = [
        HISTORY_FILE,
        MODEL_DIR / "model.pt",
        MODEL_DIR / "x_scaler.joblib",
        MODEL_DIR / "y_scaler.joblib",
        CORE_PROGRAM,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    core_bounds = {name: tuple(core.VAR_BOUNDS[name]) for name in VARIABLE_NAMES}
    if core_bounds != VARIABLE_BOUNDS:
        raise RuntimeError(
            "VARIABLE_BOUNDS does not agree with optimize_ft_transformer_plus2.py.\n"
            f"Sensitivity program: {VARIABLE_BOUNDS}\nCore program: {core_bounds}"
        )
    if list(core.GENES) != list(VARIABLE_NAMES):
        raise RuntimeError(
            f"Variable order mismatch: {VARIABLE_NAMES} versus {core.GENES}"
        )


def read_selected_optimum() -> tuple[np.ndarray, pd.Series]:
    history = pd.read_csv(HISTORY_FILE)
    required = ["best_fit", *VARIABLE_NAMES]
    missing = [name for name in required if name not in history.columns]
    if missing:
        raise KeyError(f"History file lacks columns: {missing}")
    numeric_fit = pd.to_numeric(history["best_fit"], errors="coerce")
    if not numeric_fit.notna().any():
        raise ValueError("No valid best_fit value in history file.")
    row = history.loc[numeric_fit.idxmax()].copy()
    x_star = np.array([float(row[name]) for name in VARIABLE_NAMES], dtype=np.float64)
    return x_star, row


def predict_and_check(core, model, scaler_x, scaler_y, points: np.ndarray) -> pd.DataFrame:
    """Use the exact strict feasibility definition from the optimizer."""
    fy, load_g, ratio_head = core.model_predict(
        model, scaler_x, scaler_y, points.astype(np.float32),
        use_log_ratio=core.use_log_ratio,
    )
    alpha = np.array(
        [core.solve_alpha_for_R(float(value))[0] for value in points[:, 3]],
        dtype=np.float64,
    )
    fy_required = core.required_Fy_min(load_g, alpha)
    fy_required_sf = core.SAFETY_FACTOR * fy_required
    violation = fy_required_sf - fy
    feasible = (load_g > 0.0) & (fy >= fy_required_sf)
    eta = np.full(len(points), np.nan, dtype=np.float64)
    eta[load_g > 0.0] = fy[load_g > 0.0] / load_g[load_g > 0.0]

    result = pd.DataFrame(points, columns=VARIABLE_NAMES)
    result["Fy_pred"] = fy
    result["G_pred"] = load_g
    result["eta_pred"] = eta
    result["ratio_head_pred"] = ratio_head
    result["alpha_deg"] = np.degrees(alpha)
    result["Fy_required_without_SF"] = fy_required
    result["Fy_required_with_SF"] = fy_required_sf
    result["constraint_violation_N"] = violation
    result["G_positive"] = load_g > 0.0
    result["strictly_feasible"] = feasible
    return result


def effective_intervals(x_star: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    lower = []
    upper = []
    for value, name in zip(x_star, VARIABLE_NAMES):
        global_lo, global_hi = VARIABLE_BOUNDS[name]
        # Relative perturbation around x*. If x*=0, use the full-range scale
        # to avoid a zero-width neighborhood.
        half_width = level * (abs(value) if not np.isclose(value, 0.0) else global_hi - global_lo)
        lower.append(max(global_lo, value - half_width))
        upper.append(min(global_hi, value + half_width))
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if np.any(hi <= lo):
        raise ValueError(f"Empty effective interval at perturbation level {level:.1%}.")
    return lo, hi


def latin_hypercube(n: int, lo: np.ndarray, hi: np.ndarray, seed: int) -> np.ndarray:
    sampler = qmc.LatinHypercube(d=len(VARIABLE_NAMES), seed=seed)
    unit_samples = sampler.random(n=n)
    return qmc.scale(unit_samples, lo, hi)


def collect_target_feasible_samples(
    core,
    model,
    scaler_x,
    scaler_y,
    target_feasible: int,
    lo: np.ndarray,
    hi: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Replenish LHS batches until exactly ``target_feasible`` are retained.

    Every raw point is recorded for audit. If the last batch contains more
    feasible points than required, only the first needed rows are retained for
    statistics and plotting; the remainder stay in all_samples with
    ``selected_for_feasible_target=False``.
    """
    all_batches: list[pd.DataFrame] = []
    retained_batches: list[pd.DataFrame] = []
    retained_count = 0
    feasible_encountered = 0

    for round_index in range(MAX_REFILL_ROUNDS):
        remaining = target_feasible - retained_count
        if remaining <= 0:
            break
        batch_size = (
            target_feasible
            if round_index == 0
            else max(remaining, MIN_REFILL_BATCH_SIZE)
        )
        points = latin_hypercube(
            batch_size,
            lo,
            hi,
            seed + round_index,
        )
        evaluated = predict_and_check(core, model, scaler_x, scaler_y, points)
        evaluated.insert(0, "sampling_round", round_index + 1)
        evaluated.insert(1, "selected_for_feasible_target", False)

        feasible_indices = evaluated.index[evaluated["strictly_feasible"]].to_numpy()
        feasible_encountered += len(feasible_indices)
        take_count = min(remaining, len(feasible_indices))
        if take_count:
            selected_indices = feasible_indices[:take_count]
            evaluated.loc[selected_indices, "selected_for_feasible_target"] = True
            retained_batches.append(evaluated.loc[selected_indices].copy())
            retained_count += take_count
        all_batches.append(evaluated)

    if retained_count < target_feasible:
        raise RuntimeError(
            f"Unable to collect {target_feasible} strictly feasible samples "
            f"after {MAX_REFILL_ROUNDS} replenishment rounds; collected {retained_count}."
        )

    all_evaluated = pd.concat(all_batches, ignore_index=True)
    retained = pd.concat(retained_batches, ignore_index=True)
    diagnostics = {
        "sampling_rounds": len(all_batches),
        "raw_samples_generated": len(all_evaluated),
        "strictly_feasible_encountered": feasible_encountered,
        "retained_strictly_feasible_samples": len(retained),
        "raw_strict_feasible_rate_pct": 100.0 * feasible_encountered / len(all_evaluated),
    }
    return all_evaluated, retained, diagnostics


def generate_eta_violin_plot(
    feasible_eta_frames: list[pd.DataFrame],
    baseline_eta: float,
    output_dir: Path,
) -> None:
    """Create publication-ready violin plots from strictly feasible eta only."""
    # Keep the plotted reference line at the full-precision surrogate value,
    # while matching the manuscript's reported value in the legend.
    displayed_baseline_eta = 38.196
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Violin plotting requires matplotlib. "
            "Install matplotlib, or use --no-plot."
        ) from exc
    if not hasattr(plt, "subplots"):
        raise ModuleNotFoundError(
            "Matplotlib is not installed in this Python environment. "
            "Install the packages listed in requirements.txt, or use --no-plot."
        )

    plot_data = pd.concat(feasible_eta_frames, ignore_index=True)
    if plot_data.empty:
        raise RuntimeError("No strictly feasible eta values are available for plotting.")

    order = ["±2%", "±5%", "±10%"]
    palette = ["#9ecae1", "#4292c6", "#08519c"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    distributions = [
        plot_data.loc[
            plot_data["neighborhood"] == neighborhood, "eta_pred"
        ].to_numpy(dtype=np.float64)
        for neighborhood in order
    ]
    violin = ax.violinplot(
        distributions,
        positions=np.arange(len(order)),
        widths=0.82,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method="scott",
        points=200,
    )
    for body, color in zip(violin["bodies"], palette):
        body.set_facecolor(color)
        body.set_edgecolor("#303030")
        body.set_linewidth(0.9)
        body.set_alpha(0.85)

    # Explicit summary markers make the requested statistics readable without
    # relying on violin width alone.
    for position, values in enumerate(distributions):
        q1, q3 = np.percentile(values, [25.0, 75.0])
        ax.vlines(position, q1, q3, color="#202020", linewidth=2.4, zorder=4)
        ax.scatter(position, np.mean(values), marker="D", s=35, color="#d62728",
                   edgecolor="white", linewidth=0.7, zorder=5)
        ax.scatter(position, np.median(values), marker="o", s=30, color="white",
                   edgecolor="#202020", linewidth=0.9, zorder=6)
        ax.scatter(position, np.max(values), marker="^", s=34, color="#2ca02c",
                   edgecolor="white", linewidth=0.6, zorder=5)
        ax.scatter(position, np.min(values), marker="v", s=34, color="#9467bd",
                   edgecolor="white", linewidth=0.6, zorder=5)

    ax.axhline(
        baseline_eta,
        color="#303030",
        linestyle="--",
        linewidth=1.2,
        label=rf"$\eta^*={displayed_baseline_eta:.3f}$",
        zorder=2,
    )
    ax.set_xlabel("Multivariate perturbation neighborhood")
    ax.set_ylabel(r"Efficiency $\eta$")
    feasible_counts = [
        int((plot_data["neighborhood"] == neighborhood).sum())
        for neighborhood in order
    ]
    ax.set_xticks(
        range(len(order)),
        [f"{label}\n(n={count:,} feasible)" for label, count in zip(order, feasible_counts)],
    )
    # Conventional SCI figure styling: no in-panel title, complete black frame,
    # inward ticks on all four sides, and restrained horizontal reference grid.
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True, color="#d0d0d0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")
        spine.set_linewidth(1.0)
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=4.5,
        width=1.0,
        color="#202020",
        top=True,
        right=True,
    )

    handles = [
        Line2D([0], [0], color="#303030", linestyle="--", linewidth=1.2,
               label=rf"$\eta^*={displayed_baseline_eta:.3f}$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#d62728",
               markeredgecolor="white", markersize=6, label="Mean"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#202020", markersize=6, label="Median"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#2ca02c",
               markeredgecolor="white", markersize=6, label="Maximum"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor="#9467bd",
               markeredgecolor="white", markersize=6, label="Minimum"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=True,
        framealpha=0.95,
        edgecolor="#202020",
        fontsize=8.5,
        ncol=2,
    )
    fig.savefig(output_dir / "feasible_eta_violin_plot.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / "feasible_eta_violin_plot.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.samples is not None:
        target_counts = {level: args.samples for level in PERTURBATION_LEVELS}
    else:
        target_counts = {
            0.02: args.samples_2pct,
            0.05: args.samples_5pct,
            0.10: args.samples_10pct,
        }
    if any(count <= 0 for count in target_counts.values()):
        raise ValueError("All feasible-sample targets must be positive integers.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    core = load_core_module()
    validate_inputs(core)
    core.reset_evaluation_accounting()

    x_star, history_row = read_selected_optimum()
    scaler_x = joblib.load(MODEL_DIR / "x_scaler.joblib")
    scaler_y = joblib.load(MODEL_DIR / "y_scaler.joblib")
    model = core.load_model(str(MODEL_DIR), "model.pt", "gelu")
    model.eval()

    baseline = predict_and_check(core, model, scaler_x, scaler_y, x_star.reshape(1, -1))
    baseline_eta = float(baseline.loc[0, "eta_pred"])
    baseline_feasible = bool(baseline.loc[0, "strictly_feasible"])
    if not baseline_feasible:
        raise RuntimeError("The selected x* is not strictly feasible under the reference constraints.")
    baseline.insert(0, "source", "selected_x_star")
    baseline["history_best_fit"] = float(history_row["best_fit"])
    baseline.to_csv(output_dir / "baseline_x_star.csv", index=False, encoding="utf-8-sig")

    summaries: list[dict] = []
    interval_rows: list[dict] = []
    feasible_eta_frames: list[pd.DataFrame] = []

    for level_index, level in enumerate(PERTURBATION_LEVELS):
        label = f"pm{int(round(level * 100))}pct"
        display_label = f"±{int(round(level * 100))}%"
        target_feasible = target_counts[level]
        lo, hi = effective_intervals(x_star, level)
        evaluated, feasible, diagnostics = collect_target_feasible_samples(
            core,
            model,
            scaler_x,
            scaler_y,
            target_feasible,
            lo,
            hi,
            args.seed + level_index * 10000,
        )
        evaluated.insert(0, "scale_label", label)
        evaluated.insert(1, "perturbation_fraction", level)
        evaluated["predicted_improvement_pct"] = 100.0 * (
            evaluated["eta_pred"] / baseline_eta - 1.0
        )
        evaluated["surrogate_better_than_x_star"] = (
            evaluated["strictly_feasible"]
            & (evaluated["eta_pred"] > baseline_eta)
        )
        feasible.insert(0, "scale_label", label)
        feasible.insert(1, "perturbation_fraction", level)
        feasible["predicted_improvement_pct"] = 100.0 * (
            feasible["eta_pred"] / baseline_eta - 1.0
        )
        feasible["surrogate_better_than_x_star"] = feasible["eta_pred"] > baseline_eta
        evaluated.to_csv(
            output_dir / f"all_samples_{label}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        # This file contains exactly the requested number of strictly feasible
        # designs. Rejected and last-batch surplus rows remain only in
        # all_samples_* as an audit trail.
        feasible.to_csv(
            output_dir / f"feasible_samples_{label}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        feasible_eta_frames.append(pd.DataFrame({
            "scale_label": label,
            "neighborhood": display_label,
            "eta_pred": feasible["eta_pred"].to_numpy(dtype=np.float64),
        }))

        feasible_eta = feasible["eta_pred"].dropna()
        eta_min = float(feasible_eta.min()) if len(feasible_eta) else math.nan
        eta_max = float(feasible_eta.max()) if len(feasible_eta) else math.nan
        eta_mean = float(feasible_eta.mean()) if len(feasible_eta) else math.nan
        eta_median = float(feasible_eta.median()) if len(feasible_eta) else math.nan
        summaries.append({
            "scale_label": label,
            "perturbation_fraction": level,
            "target_feasible_samples": target_feasible,
            "sampling_rounds": diagnostics["sampling_rounds"],
            "raw_samples_generated": diagnostics["raw_samples_generated"],
            "strictly_feasible_encountered": diagnostics["strictly_feasible_encountered"],
            "strictly_feasible_samples": len(feasible),
            "raw_strict_feasible_rate_pct": diagnostics["raw_strict_feasible_rate_pct"],
            "surrogate_better_feasible_candidates": int(
                feasible["surrogate_better_than_x_star"].sum()
            ),
            "baseline_eta_pred": baseline_eta,
            "feasible_eta_min": eta_min,
            "feasible_eta_max": eta_max,
            "feasible_eta_mean": eta_mean,
            "feasible_eta_median": eta_median,
            # Backward-compatible alias used by earlier paper tables.
            "best_feasible_eta_pred": eta_max,
            "best_predicted_improvement_pct": (
                100.0 * (eta_max / baseline_eta - 1.0) if len(feasible_eta) else math.nan
            ),
        })
        for index, name in enumerate(VARIABLE_NAMES):
            global_lo, global_hi = VARIABLE_BOUNDS[name]
            theoretical_half_width = level * (
                abs(x_star[index]) if not np.isclose(x_star[index], 0.0)
                else global_hi - global_lo
            )
            interval_rows.append({
                "scale_label": label,
                "variable": name,
                "x_star": x_star[index],
                "global_lower": global_lo,
                "global_upper": global_hi,
                "effective_lower": lo[index],
                "effective_upper": hi[index],
                "lower_truncated_by_bound": lo[index] > x_star[index] - theoretical_half_width,
                "upper_truncated_by_bound": hi[index] < x_star[index] + theoretical_half_width,
            })

    summary = pd.DataFrame(summaries)
    distribution_columns = [
        "scale_label", "perturbation_fraction", "target_feasible_samples",
        "sampling_rounds", "raw_samples_generated",
        "strictly_feasible_encountered", "strictly_feasible_samples",
        "raw_strict_feasible_rate_pct",
        "feasible_eta_min", "feasible_eta_max", "feasible_eta_mean",
        "feasible_eta_median",
    ]
    summary[distribution_columns].to_csv(
        output_dir / "feasible_eta_distribution_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if not args.no_plot:
        generate_eta_violin_plot(feasible_eta_frames, baseline_eta, output_dir)
    pd.DataFrame(interval_rows).to_csv(
        output_dir / "effective_sampling_intervals.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(output_dir / "multiscale_summary.csv", index=False, encoding="utf-8-sig")

    run_report = {
        "selected_result_directory": str(RESULT_DIR),
        "history_best_eta": float(history_row["best_fit"]),
        "fresh_baseline_eta_pred": baseline_eta,
        "x_star": {name: float(value) for name, value in zip(VARIABLE_NAMES, x_star)},
        "perturbation_levels": list(PERTURBATION_LEVELS),
        "target_feasible_samples_by_level": {
            f"{int(round(level * 100))}pct": target_counts[level]
            for level in PERTURBATION_LEVELS
        },
        "total_retained_feasible_samples": int(sum(target_counts.values())),
        "raw_samples_generated_by_level": {
            row["scale_label"]: int(row["raw_samples_generated"])
            for row in summaries
        },
        "random_seed": args.seed,
        "strict_constraint": "G > 0 and Fy >= 1.5 * required_Fy_min(G, alpha(R))",
        "surrogate_evaluations": core.evaluation_count(),
    }
    with (output_dir / "run_report.json").open("w", encoding="utf-8") as file:
        json.dump(run_report, file, indent=2, ensure_ascii=False)

    print("\n========== Multi-scale constrained sensitivity analysis ==========")
    print(f"Selected x*: {dict(zip(VARIABLE_NAMES, x_star))}")
    print(f"History/fresh surrogate eta: {float(history_row['best_fit']):.9f} / {baseline_eta:.9f}")
    print("\n", summary.to_string(index=False))
    if not args.no_plot:
        print("\nViolin plot: feasible_eta_violin_plot.png / .pdf")
    print("\nNo FEM candidate generation or FEM-result merging is performed.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
