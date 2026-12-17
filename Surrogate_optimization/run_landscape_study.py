"""Numerical studies for landscape characterization.

Two deliberately compact studies are provided:

``landscape``
    Multistart derivative-free local searches over the strict-feasible
    surrogate landscape.  This is a numerical characterization, not a proof
    of global topology.

``epsilon``
    A paired fixed-budget comparison of the submitted solver with epsilon
    annealing enabled and disabled.  Repair remains enabled in both cases.

The script is path-independent and is intended to be launched from the
repository root, for example::

    uv run python Surrogate_optimization/run_landscape_study.py all
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import qmc


SCRIPT_DIR = Path(__file__).resolve().parent
RATIO_STUDY_PROGRAM = SCRIPT_DIR / "run_gade_ratio_study.py"
MODEL_DIR = SCRIPT_DIR / "runs" / "ft_transformer_plus"
MODEL_FILES = ("model.pt", "x_scaler.joblib", "y_scaler.joblib")

LANDSCAPE_SEED = 20260825
LANDSCAPE_STARTS = 30
LANDSCAPE_POOL = 10_000
LANDSCAPE_OFFSPRING = 100
LANDSCAPE_SIGMA_START = 0.05
LANDSCAPE_SIGMA_SHRINK = 0.7
LANDSCAPE_SIGMA_MIN = 0.001
LANDSCAPE_MAX_ITERATIONS = 80
LANDSCAPE_IMPROVEMENT_TOL = 1e-8
CLUSTER_RADII = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10)

EPSILON_SEED_START = 2025
EPSILON_SEEDS = 10
EPSILON_BUDGET = 10_000
EPSILON_CHECKPOINT_STEP = 100
EPSILON_TARGET_RELATIVE_GAP = 0.0005
EPSILON_DE_RATIO = 0.25


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Python module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load_module("landscape_ratio_study", RATIO_STUDY_PROGRAM)
C = R.C


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_hashes() -> dict[str, str]:
    return {name: file_sha256(MODEL_DIR / name) for name in MODEL_FILES}


def json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=json_value), encoding="utf-8")


def create_output_dir(stem: str, requested: Path | None) -> Path:
    if requested is not None:
        output = requested.resolve()
    else:
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        output = SCRIPT_DIR / "runs" / f"landscape_{stem}_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def model_bundle():
    scaler_x, scaler_y = C.load_scalers(str(MODEL_DIR))
    model = C.load_model(str(MODEL_DIR), "model.pt", C.activation)
    return model, scaler_x, scaler_y


def design_bounds() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower = np.array([C.VAR_BOUNDS[gene][0] for gene in C.GENES], dtype=np.float64)
    upper = np.array([C.VAR_BOUNDS[gene][1] for gene in C.GENES], dtype=np.float64)
    return lower, upper, upper - lower


def reflect_unit_box(values: np.ndarray) -> np.ndarray:
    reflected = np.mod(values, 2.0)
    return np.where(reflected <= 1.0, reflected, 2.0 - reflected)


def evaluate_normalized(points, model, scaler_x, scaler_y):
    lower, _, span = design_bounds()
    normalized = np.atleast_2d(np.asarray(points, dtype=np.float64))
    designs = lower + normalized * span
    _, force, weight, need, _ = C.population_fitness(
        [row for row in designs], model, scaler_x, scaler_y, eps=0.0
    )
    violation = C.SAFETY_FACTOR * need - force
    eta = force / np.maximum(weight, C.EPS)
    return designs, eta, violation, force, weight


def maximin_subset(points: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Select a dispersed subset without changing the sampled points."""
    if len(points) < count:
        raise ValueError(f"Only {len(points)} feasible points are available for {count} starts.")
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(len(points)))]
    min_distance = np.linalg.norm(points - points[selected[0]], axis=1)
    min_distance[selected[0]] = -np.inf
    while len(selected) < count:
        index = int(np.argmax(min_distance))
        selected.append(index)
        distance = np.linalg.norm(points - points[index], axis=1)
        min_distance = np.minimum(min_distance, distance)
        min_distance[selected] = -np.inf
    return points[np.asarray(selected)]


def connected_component_summary(endpoints: np.ndarray) -> pd.DataFrame:
    if len(endpoints) == 1:
        distances = np.zeros((1, 1), dtype=np.float64)
    else:
        distances = squareform(pdist(endpoints, metric="euclidean"))
    rows = []
    for radius in CLUSTER_RADII:
        adjacency = (distances <= radius).astype(np.int8)
        np.fill_diagonal(adjacency, 1)
        count, labels = connected_components(csr_matrix(adjacency), directed=False)
        sizes = sorted(np.bincount(labels).tolist(), reverse=True)
        rows.append(
            {
                "normalized_radius": radius,
                "connected_components": int(count),
                "component_sizes": ";".join(str(size) for size in sizes),
                "largest_component_fraction": sizes[0] / len(endpoints),
            }
        )
    return pd.DataFrame(rows)


def run_landscape(args, output_dir: Path) -> dict[str, Any]:
    starts = 5 if args.smoke else args.landscape_starts
    pool_size = 2_000 if args.smoke else args.landscape_pool
    offspring_count = 30 if args.smoke else args.landscape_offspring
    max_iterations = 20 if args.smoke else args.landscape_max_iterations
    seed = args.landscape_seed
    set_seed(seed)
    C.reset_evaluation_accounting()
    model, scaler_x, scaler_y = model_bundle()

    sampler = qmc.LatinHypercube(d=len(C.GENES), seed=seed)
    pool_z = sampler.random(pool_size)
    _, pool_eta, pool_violation, _, _ = evaluate_normalized(
        pool_z, model, scaler_x, scaler_y
    )
    feasible_z = pool_z[pool_violation <= 0.0]
    start_z = maximin_subset(feasible_z, starts, seed + 1)
    rng = np.random.default_rng(seed + 2)

    rows: list[dict[str, Any]] = []
    endpoint_z: list[np.ndarray] = []
    for start_index, initial in enumerate(start_z, start=1):
        current = initial.copy()
        initial_x, initial_eta, initial_violation, _, _ = evaluate_normalized(
            current, model, scaler_x, scaler_y
        )
        best_eta = float(initial_eta[0])
        sigma = args.landscape_sigma_start
        iterations = 0
        accepted_moves = 0
        while sigma >= args.landscape_sigma_min and iterations < max_iterations:
            candidates = reflect_unit_box(
                current + rng.normal(0.0, sigma, size=(offspring_count, len(C.GENES)))
            )
            _, eta, violation, _, _ = evaluate_normalized(
                candidates, model, scaler_x, scaler_y
            )
            feasible_indices = np.flatnonzero(violation <= 0.0)
            improved = False
            if feasible_indices.size:
                candidate_index = int(feasible_indices[np.argmax(eta[feasible_indices])])
                if eta[candidate_index] > best_eta + LANDSCAPE_IMPROVEMENT_TOL:
                    current = candidates[candidate_index].copy()
                    best_eta = float(eta[candidate_index])
                    accepted_moves += 1
                    improved = True
            if not improved:
                sigma *= args.landscape_sigma_shrink
            iterations += 1

        final_x, final_eta, final_violation, final_force, final_weight = evaluate_normalized(
            current, model, scaler_x, scaler_y
        )
        if final_violation[0] > 1e-10:
            raise AssertionError(f"Landscape endpoint {start_index} is not strictly feasible.")
        endpoint_z.append(current.copy())
        row = {
            "start": start_index,
            "initial_eta": float(initial_eta[0]),
            "initial_violation_N": float(initial_violation[0]),
            "final_eta": float(final_eta[0]),
            "final_violation_N": float(final_violation[0]),
            "final_Fm_N": float(final_force[0]),
            "final_G0_N": float(final_weight[0]),
            "iterations": iterations,
            "accepted_moves": accepted_moves,
            "final_sigma_normalized": sigma,
        }
        for index, gene in enumerate(C.GENES):
            row[f"initial_{gene}"] = float(initial_x[0, index])
            row[f"final_{gene}"] = float(final_x[0, index])
            row[f"final_z_{gene}"] = float(current[index])
        rows.append(row)

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "landscape_runs.csv", index=False, encoding="utf-8")
    endpoints = np.stack(endpoint_z)
    components = connected_component_summary(endpoints)
    components.to_csv(
        output_dir / "landscape_cluster_stability.csv", index=False, encoding="utf-8"
    )

    eta = runs.final_eta.to_numpy()
    summary: dict[str, Any] = {
        "strict_feasible_pool_points": int(len(feasible_z)),
        "starts": int(starts),
        "strict_feasible_endpoints": int(np.sum(runs.final_violation_N <= 1e-10)),
        "eta_median": float(np.median(eta)),
        "eta_q1": float(np.quantile(eta, 0.25)),
        "eta_q3": float(np.quantile(eta, 0.75)),
        "eta_min": float(np.min(eta)),
        "eta_max": float(np.max(eta)),
        "eta_relative_range_pct": float((np.max(eta) - np.min(eta)) / np.max(eta) * 100.0),
        "normalized_pairwise_distance_median": float(np.median(pdist(endpoints))),
        "normalized_pairwise_distance_max": float(np.max(pdist(endpoints))),
        "surrogate_evaluations": C.evaluation_count(),
        "checkpoint_sha256": checkpoint_hashes(),
    }
    for gene in C.GENES:
        summary[f"{gene}_min"] = float(runs[f"final_{gene}"].min())
        summary[f"{gene}_max"] = float(runs[f"final_{gene}"].max())
    write_json(output_dir / "landscape_summary.json", summary)
    return summary


def locf(history: pd.DataFrame, checkpoints: np.ndarray, column: str) -> np.ndarray:
    x = history.evaluation.to_numpy()
    y = history[column].to_numpy(dtype=float)
    indices = np.maximum(np.searchsorted(x, checkpoints, side="right") - 1, 0)
    return y[indices]


def aggregate_epsilon_runs(
    results: list[dict[str, Any]],
    histories: list[pd.DataFrame],
    budget: int,
    checkpoint_step: int,
    output_dir: Path,
) -> pd.DataFrame:
    reference = float(np.nanmax([result["final_best_eta"] for result in results]))
    target = reference * (1.0 - EPSILON_TARGET_RELATIVE_GAP)
    checkpoints = np.arange(R.POPULATION_SIZE, budget + 1, checkpoint_step)
    if checkpoints[-1] != budget:
        checkpoints = np.append(checkpoints, budget)
    metric_rows = []
    curve_rows = []
    for result, history in zip(results, histories):
        eta = locf(history, checkpoints, "best_eta")
        regret = np.maximum(0.0, (reference - eta) / abs(reference))
        regret_auc = float(np.trapezoid(regret, checkpoints) / (checkpoints[-1] - checkpoints[0]))
        hit = np.flatnonzero(eta >= target)
        metric_rows.append(
            {
                **result,
                "eta_reference": reference,
                "eta_target": target,
                "eta_at_budget": float(eta[-1]),
                "regret_auc": regret_auc,
                "target_hit": bool(hit.size),
                "evaluations_to_target": float(checkpoints[hit[0]]) if hit.size else np.nan,
            }
        )
        curve_rows.extend(
            {
                "epsilon_mode": result["epsilon_mode"],
                "seed": result["seed"],
                "evaluation": int(checkpoint),
                "best_eta": float(value),
            }
            for checkpoint, value in zip(checkpoints, eta)
        )
    metrics = pd.DataFrame(metric_rows)
    curves = pd.DataFrame(curve_rows)
    metrics.to_csv(output_dir / "epsilon_metrics_by_run.csv", index=False, encoding="utf-8")
    curves.to_csv(output_dir / "epsilon_curves.csv", index=False, encoding="utf-8")

    summary_rows = []
    for mode, group in metrics.groupby("epsilon_mode", sort=False):
        row: dict[str, Any] = {
            "epsilon_mode": mode,
            "runs": len(group),
            "target_hit_rate": float(group.target_hit.mean()),
        }
        for source, label in (
            ("eta_at_budget", "eta"),
            ("regret_auc", "regret_auc"),
            ("evaluations_to_target", "evaluations_to_target"),
        ):
            values = group[source].dropna().to_numpy(dtype=float)
            row[f"{label}_median"] = float(np.median(values)) if values.size else np.nan
            row[f"{label}_q1"] = float(np.quantile(values, 0.25)) if values.size else np.nan
            row[f"{label}_q3"] = float(np.quantile(values, 0.75)) if values.size else np.nan
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "epsilon_summary.csv", index=False, encoding="utf-8")

    paired = metrics.pivot(index="seed", columns="epsilon_mode", values=["eta_at_budget", "regret_auc", "evaluations_to_target"])
    paired.columns = [f"{metric}_{mode}" for metric, mode in paired.columns]
    if {"eta_at_budget_on", "eta_at_budget_off"}.issubset(paired.columns):
        paired["eta_on_minus_off"] = paired.eta_at_budget_on - paired.eta_at_budget_off
    if {"regret_auc_on", "regret_auc_off"}.issubset(paired.columns):
        paired["regret_auc_on_minus_off"] = paired.regret_auc_on - paired.regret_auc_off
    paired.reset_index().to_csv(output_dir / "epsilon_paired_differences.csv", index=False, encoding="utf-8")
    write_json(
        output_dir / "epsilon_reference_and_target.json",
        {"reference": reference, "target": target, "relative_gap": EPSILON_TARGET_RELATIVE_GAP},
    )
    return summary


def run_epsilon(args, output_dir: Path) -> pd.DataFrame:
    seeds = 2 if args.smoke else args.epsilon_seeds
    budget = 1_500 if args.smoke else args.epsilon_budget
    checkpoint_step = min(args.epsilon_checkpoint_step, budget - R.POPULATION_SIZE)
    scaler_x, scaler_y = C.load_scalers(str(MODEL_DIR))
    model = C.load_model(str(MODEL_DIR), "model.pt", C.activation)
    previous_epsilon = C.ENABLE_EPSILON
    previous_repair = C.ENABLE_REPAIR
    C.ENABLE_REPAIR = True
    results: list[dict[str, Any]] = []
    histories: list[pd.DataFrame] = []
    initial_hashes: dict[str, str] = {}
    try:
        total = seeds * 2
        completed = 0
        for seed in range(EPSILON_SEED_START, EPSILON_SEED_START + seeds):
            initial = R.shared_initial_population(seed)
            initial_array = np.asarray(initial, dtype=np.float64)
            initial_path = output_dir / f"shared_initial_population_seed_{seed}.npy"
            np.save(initial_path, initial_array)
            initial_hashes[str(seed)] = file_sha256(initial_path)
            for enabled in (True, False):
                C.ENABLE_EPSILON = enabled
                mode = "on" if enabled else "off"
                run_dir = output_dir / f"epsilon_{mode}" / f"seed_{seed}"
                result, history = R.run_one(
                    EPSILON_DE_RATIO,
                    seed,
                    initial,
                    model,
                    scaler_x,
                    scaler_y,
                    run_dir,
                    budget,
                )
                result["epsilon_mode"] = mode
                result["epsilon_enabled"] = enabled
                result["repair_enabled"] = True
                result["initial_population_sha256"] = initial_hashes[str(seed)]
                results.append(result)
                histories.append(history)
                completed += 1
                print(
                    f"[epsilon {completed}/{total}] seed={seed}, mode={mode}, "
                    f"eta={result['final_best_eta']:.8f}, evaluations={result['evaluations_used']}",
                    flush=True,
                )
    finally:
        C.ENABLE_EPSILON = previous_epsilon
        C.ENABLE_REPAIR = previous_repair

    pd.DataFrame(results).to_csv(
        output_dir / "epsilon_raw_run_summary.csv", index=False, encoding="utf-8"
    )
    summary = aggregate_epsilon_runs(
        results, histories, budget, checkpoint_step, output_dir
    )
    write_json(
        output_dir / "epsilon_configuration.json",
        {
            "model_dir": MODEL_DIR,
            "checkpoint_sha256": checkpoint_hashes(),
            "seed_start": EPSILON_SEED_START,
            "number_of_seeds": seeds,
            "de_ratio": EPSILON_DE_RATIO,
            "repair_enabled_for_all_runs": True,
            "epsilon_modes": ["on", "off"],
            "epsilon_start_N": C.EPSILON_START,
            "epsilon_decay_generations": C.EPSILON_DECAY_GENS,
            "budget_unique_surrogate_evaluations": budget,
            "checkpoint_step": checkpoint_step,
            "target_relative_gap": EPSILON_TARGET_RELATIVE_GAP,
            "shared_initial_population_sha256": initial_hashes,
        },
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("landscape", "epsilon", "all"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--landscape-seed", type=int, default=LANDSCAPE_SEED)
    parser.add_argument("--landscape-starts", type=int, default=LANDSCAPE_STARTS)
    parser.add_argument("--landscape-pool", type=int, default=LANDSCAPE_POOL)
    parser.add_argument("--landscape-offspring", type=int, default=LANDSCAPE_OFFSPRING)
    parser.add_argument("--landscape-sigma-start", type=float, default=LANDSCAPE_SIGMA_START)
    parser.add_argument("--landscape-sigma-shrink", type=float, default=LANDSCAPE_SIGMA_SHRINK)
    parser.add_argument("--landscape-sigma-min", type=float, default=LANDSCAPE_SIGMA_MIN)
    parser.add_argument("--landscape-max-iterations", type=int, default=LANDSCAPE_MAX_ITERATIONS)
    parser.add_argument("--epsilon-seeds", type=int, default=EPSILON_SEEDS)
    parser.add_argument("--epsilon-budget", type=int, default=EPSILON_BUDGET)
    parser.add_argument("--epsilon-checkpoint-step", type=int, default=EPSILON_CHECKPOINT_STEP)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.study == "all" and args.output_dir is not None:
        raise ValueError("--output-dir is only accepted for one study at a time.")
    summaries = {}
    if args.study in ("landscape", "all"):
        output = create_output_dir("landscape_smoke" if args.smoke else "landscape", args.output_dir)
        write_json(
            output / "landscape_configuration.json",
            {
                "model_dir": MODEL_DIR,
                "checkpoint_sha256": checkpoint_hashes(),
                "seed": args.landscape_seed,
                "starts": 5 if args.smoke else args.landscape_starts,
                "lhs_pool": 2_000 if args.smoke else args.landscape_pool,
                "offspring_per_iteration": 30 if args.smoke else args.landscape_offspring,
                "sigma_start_normalized": args.landscape_sigma_start,
                "sigma_shrink": args.landscape_sigma_shrink,
                "sigma_min_normalized": args.landscape_sigma_min,
                "max_iterations": 20 if args.smoke else args.landscape_max_iterations,
                "strict_feasibility_only": True,
                "epsilon_used": False,
                "repair_used": False,
            },
        )
        summaries["landscape"] = run_landscape(args, output)
        print(f"Landscape results: {output.resolve()}")
        print(json.dumps(summaries["landscape"], indent=2, default=json_value))
    if args.study in ("epsilon", "all"):
        output = create_output_dir("epsilon_smoke" if args.smoke else "epsilon", args.output_dir)
        summaries["epsilon"] = run_epsilon(args, output).to_dict("records")
        print(f"Epsilon results: {output.resolve()}")
        print(json.dumps(summaries["epsilon"], indent=2, default=json_value))


if __name__ == "__main__":
    main()
