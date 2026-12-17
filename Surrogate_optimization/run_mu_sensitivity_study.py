#!/usr/bin/env python
"""Run a controlled friction-coefficient sensitivity study for Reviewer 2.7.

The study reuses the validated FT-Transformer and the current hybrid GA--DE
implementation.  For each random seed, all friction coefficients start from
the same initial population and receive the same unique-surrogate-evaluation
budget.  The reported design for each friction coefficient is the best strictly
feasible solution identified across the requested independent runs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
RATIO_STUDY_PROGRAM = SCRIPT_DIR / "run_gade_ratio_study.py"
DEFAULT_MODEL_DIR = SCRIPT_DIR / "runs" / "ft_transformer_plus"
DEFAULT_MUS = [0.25, 0.30, 0.35, 0.40, 0.45]
DEFAULT_SEED_START = 2025
DEFAULT_SEEDS = 10
DEFAULT_BUDGET = 10_000
DEFAULT_DE_RATIO = 0.25


def load_ratio_study():
    """Load the existing fixed-budget GA--DE study implementation."""
    spec = importlib.util.spec_from_file_location("gade_ratio_study_for_mu", RATIO_STUDY_PROGRAM)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load ratio-study program: {RATIO_STUDY_PROGRAM}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_ratio_study()
C = S.C


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mus", type=float, nargs="+", default=DEFAULT_MUS)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--de-ratio", type=float, default=DEFAULT_DE_RATIO)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two seeds with a reduced budget to validate the workflow.",
    )
    return parser.parse_args()


def json_value(value: Any):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def mu_directory_name(mu: float) -> str:
    return f"mu_{mu:.2f}".replace(".", "p")


def add_mechanics_outputs(result: dict[str, Any], mu: float) -> dict[str, Any]:
    """Add the two demand branches at the selected strictly feasible design."""
    row = dict(result)
    row["mu"] = float(mu)
    if "best_G" not in row:
        return row

    wheel_weight = float(row["best_G"])
    alpha = math.radians(float(row["best_alpha_deg"]))
    system_weight = 3.0 * wheel_weight + float(C.G0)
    geometric_kappa = 1.0 + float(C.h_mm) / float(C.R1_mm)
    traction_demand = (
        system_weight
        * math.hypot(1.0, geometric_kappa)
        / (3.0 * float(mu))
    )
    radial_denominator = 1.0 + float(C.KAPPA) * (
        math.cos(alpha) - float(mu) * math.sin(alpha)
    )
    radial_demand = system_weight / radial_denominator
    design_demand = max(traction_demand, radial_demand)

    row.update(
        {
            "system_weight_N": system_weight,
            "geometric_kappa": geometric_kappa,
            "traction_demand_N": traction_demand,
            "radial_demand_N": radial_demand,
            "Fm_design_N": design_demand,
            "safety_adjusted_demand_N": float(C.SAFETY_FACTOR) * design_demand,
            "governing_branch": (
                "traction" if traction_demand >= radial_demand else "radial_detachment"
            ),
        }
    )
    return row


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Select the best identified design and retain run-to-run eta statistics."""
    rows: list[dict[str, Any]] = []
    for mu, group in raw.groupby("mu", sort=True):
        valid = group[np.isfinite(group["final_best_eta"])].copy()
        if valid.empty:
            rows.append({"mu": mu, "successful_runs": 0})
            continue
        best = valid.loc[valid["final_best_eta"].idxmax()]
        eta_q1, eta_q3 = np.percentile(valid["final_best_eta"], [25, 75])
        rows.append(
            {
                "mu": float(mu),
                "successful_runs": int(len(valid)),
                "best_seed": int(best["seed"]),
                "Fm_design_N": float(best["Fm_design_N"]),
                "governing_branch": str(best["governing_branch"]),
                "d_star_mm": float(best["best_d"]),
                "w_star_mm": float(best["best_w"]),
                "n1_star": float(best["best_n1"]),
                "Rw_star_mm": float(best["best_R"]),
                "Fm_star_N": float(best["best_Fy"]),
                "G0_star_N": float(best["best_G"]),
                "eta_star": float(best["final_best_eta"]),
                "eta_median": float(valid["final_best_eta"].median()),
                "eta_q1": float(eta_q1),
                "eta_q3": float(eta_q3),
            }
        )
    return pd.DataFrame(rows)


def write_notes(output_root: Path) -> None:
    notes = """# Friction-coefficient sensitivity study

Each friction coefficient uses the same FT-Transformer, design bounds,
maximum-payload load case, safety factor, hybrid GA--DE operators, and budget
of unique surrogate evaluations.

For a given seed, every friction coefficient starts from the same initial
population.  Ten independent seeds are used by default.  The manuscript table
reports the best strictly feasible design identified across those runs, while
the raw and summarized files retain the run-to-run terminal-efficiency
statistics.

`Fm_design_N` is the mechanics-based single-wheel adhesion demand before the
safety factor.  Strict feasibility is checked against
`Fm_star_N >= safety_factor * Fm_design_N`.
"""
    (output_root / "study_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.seeds = min(args.seeds, 2)
        args.budget = min(args.budget, 1_500)
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive.")
    if args.budget <= S.POPULATION_SIZE:
        raise ValueError(f"--budget must exceed {S.POPULATION_SIZE}.")
    if not 0.0 <= args.de_ratio <= 1.0:
        raise ValueError("--de-ratio must lie in [0, 1].")
    if any(mu <= 0.0 for mu in args.mus):
        raise ValueError("Every friction coefficient must be positive.")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (
        args.output_dir
        if args.output_dir is not None
        else SCRIPT_DIR / "runs" / f"mu_sensitivity_{timestamp}"
    )
    output_root.mkdir(parents=True, exist_ok=False)
    write_notes(output_root)

    configuration = {
        "model_dir": str(DEFAULT_MODEL_DIR),
        "friction_coefficients": [float(mu) for mu in args.mus],
        "seed_start": int(args.seed_start),
        "number_of_seeds": int(args.seeds),
        "unique_surrogate_evaluation_budget": int(args.budget),
        "population_size": int(S.POPULATION_SIZE),
        "de_ratio": float(args.de_ratio),
        "ga_ratio": float(1.0 - args.de_ratio),
        "h_mm": float(C.h_mm),
        "minimum_pipe_radius_mm": float(C.R1_mm),
        "fixed_nonwheel_mass_kg": float(C.m0),
        "safety_factor": float(C.SAFETY_FACTOR),
    }
    (output_root / "experiment_configuration.json").write_text(
        json.dumps(configuration, indent=2, default=json_value),
        encoding="utf-8",
    )

    scaler_x, scaler_y = C.load_scalers(str(DEFAULT_MODEL_DIR))
    model = C.load_model(str(DEFAULT_MODEL_DIR), S.MODEL_WEIGHTS, C.activation)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    total = len(seeds) * len(args.mus)
    completed = 0
    results: list[dict[str, Any]] = []
    original_mu = float(C.mu)

    try:
        for seed in seeds:
            initial = S.shared_initial_population(seed)
            np.save(
                output_root / f"shared_initial_population_seed_{seed}.npy",
                np.asarray(initial),
            )
            for mu in args.mus:
                completed += 1
                C.mu = float(mu)
                print(f"[{completed}/{total}] seed={seed}, mu={mu:.3f}", flush=True)
                run_dir = output_root / mu_directory_name(mu) / f"seed_{seed}"
                result, _ = S.run_one(
                    args.de_ratio,
                    seed,
                    initial,
                    model,
                    scaler_x,
                    scaler_y,
                    run_dir,
                    args.budget,
                )
                results.append(add_mechanics_outputs(result, mu))
    finally:
        C.mu = original_mu

    raw = pd.DataFrame(results)
    raw.to_csv(output_root / "raw_run_summary.csv", index=False, encoding="utf-8")
    summary = summarize(raw)
    summary.to_csv(output_root / "mu_sensitivity_summary.csv", index=False, encoding="utf-8")
    (output_root / "mu_sensitivity_summary.json").write_text(
        json.dumps(summary.to_dict("records"), indent=2, default=json_value),
        encoding="utf-8",
    )

    print(f"Completed. Results: {output_root.resolve()}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
