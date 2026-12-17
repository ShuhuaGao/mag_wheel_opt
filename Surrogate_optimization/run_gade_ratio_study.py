"""Fair, fixed-budget GA--DE mixture study for the FT-Transformer surrogate.

For every random seed, all DE ratios use the same initial population and the
same surrogate-evaluation budget. Convergence is measured by the normalized
area under the best strict-feasible regret curve (smaller is better); diversity
is measured by the area under normalized population spread (larger is better).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CORE_PROGRAM = SCRIPT_DIR / "optimize_ft_transformer_plus.py"
DEFAULT_MODEL_DIR = SCRIPT_DIR / "runs" / "ft_transformer_plus"
MODEL_WEIGHTS = "model.pt"
DEFAULT_RATIOS = [0.00, 0.15, 0.25, 0.50, 0.75, 1.00]
CURVE_DISPLAY_RATIOS = [0.00, 0.25, 1.00]
DEFAULT_SEEDS = list(range(2025, 2055))
POPULATION_SIZE = 100
DEFAULT_BUDGET = 10_000
DEFAULT_CHECKPOINT_STEP = 100
TARGET_RELATIVE_GAP = 0.0005
MAX_GENERATIONS_SAFETY = 10_000
DE_SCALE_FACTOR = 0.5
DE_CROSSOVER_RATE = 0.5


def load_core():
    spec = importlib.util.spec_from_file_location("gade_plus_core", CORE_PROGRAM)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load core optimizer: {CORE_PROGRAM}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = load_core()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def shared_initial_population(seed: int) -> list[np.ndarray]:
    """Create one initial population without querying the surrogate."""
    set_seed(seed)
    n_lhs = int(round(POPULATION_SIZE * C.INIT_LHS_PORTION))
    n_edge = int(round(POPULATION_SIZE * C.INIT_EDGE_PORTION))
    n_rand = POPULATION_SIZE - n_lhs - n_edge
    lhs = C.scale_to_bounds(C.lhs_sample(n_lhs, len(C.GENES)))
    edge = C.edge_samples(n_edge)
    random_part = np.array(
        [[np.random.uniform(*C.VAR_BOUNDS[g]) for g in C.GENES] for _ in range(n_rand)],
        dtype=np.float64,
    )
    return [C.clamp_ind(x.copy()) for x in np.vstack([lhs, edge, random_part])]


def fits_from_predictions(Fy, G, need, eps: float = 0.0) -> np.ndarray:
    fits = np.full(len(Fy), -1e12, dtype=np.float64)
    feasible = (G > 0.0) & (Fy >= C.SAFETY_FACTOR * need - eps)
    fits[feasible] = Fy[feasible] / np.maximum(G[feasible], C.EPS)
    return fits


def evaluate_population(pop, model, scaler_x, scaler_y):
    _, Fy, G, need, alpha = C.population_fitness(pop, model, scaler_x, scaler_y, eps=0.0)
    return fits_from_predictions(Fy, G, need), Fy, G, need, alpha


def deb_order(fits, Fy, G, need, eps: float) -> list[int]:
    """Sort indices from best to worst using the same Deb--epsilon rule."""
    order: list[int] = []
    for candidate in range(len(fits)):
        insert_at = len(order)
        for position, incumbent in enumerate(order):
            if C.deb_is_preferred(
                (Fy[candidate], G[candidate], need[candidate]),
                (Fy[incumbent], G[incumbent], need[incumbent]),
                eps,
            ):
                insert_at = position
                break
        order.insert(insert_at, candidate)
    return order


def de_component(pop, Fy, G, need, count, model, scaler_x, scaler_y, eps):
    """Generate standard DE/rand/1/bin survivors under Deb--epsilon selection."""
    if count == 0:
        return [], False
    n = len(pop)
    targets = np.random.choice(n, count, replace=False)
    survivors: list[np.ndarray] = []
    for idx in targets:
        try:
            r1, r2, r3 = np.random.choice([j for j in range(n) if j != idx], size=3, replace=False)
            mutant = pop[r1] + DE_SCALE_FACTOR * (pop[r2] - pop[r3])
            j_rand = np.random.randint(len(C.GENES))
            trial = np.array([mutant[j] if np.random.rand() < DE_CROSSOVER_RATE or j == j_rand else pop[idx][j]
                              for j in range(len(C.GENES))])
            trial = C.feasibility_repair(C.clamp_ind(trial), pop[idx], model, scaler_x, scaler_y)
            _, trial_fy, trial_g, trial_need, _ = C.fitness_one(trial, model, scaler_x, scaler_y, eps=eps)
        except C.EvaluationBudgetExhausted:
            return survivors, True
        if C.deb_is_preferred((trial_fy, trial_g, trial_need), (Fy[idx], G[idx], need[idx]), eps):
            survivors.append(trial)
        else:
            survivors.append(pop[idx].copy())
    return survivors, False


def ga_component(pop, fits, Fy, need, count, model, scaler_x, scaler_y, eps):
    """Generate GA children; repair performs no objective-based local search."""
    if count == 0:
        return [], False
    elite_n = min(C.ELITE_KEEP, count)
    children = [pop[i].copy() for i in np.argsort(fits)[-elite_n:]]
    while len(children) < count:
        p1 = C.tournament_select(pop, fits, C.TOURN_K, Fy, need, eps)
        p2 = C.tournament_select(pop, fits, C.TOURN_K, Fy, need, eps)
        c1, c2 = C.uniform_crossover(p1, p2, C.CROSS_P)
        for child, parent in ((C.mutate(c1, C.MUT_P), p1), (C.mutate(c2, C.MUT_P), p2)):
            try:
                children.append(C.feasibility_repair(child, parent, model, scaler_x, scaler_y))
            except C.EvaluationBudgetExhausted:
                return children, True
            if len(children) == count:
                break
    return children, False


def fill_with_survivors(offspring, pop, fits, Fy, G, need, eps):
    """Complete a partially evaluated final generation using cached parents."""
    if len(offspring) >= POPULATION_SIZE:
        return offspring[:POPULATION_SIZE]
    for idx in deb_order(fits, Fy, G, need, eps):
        offspring.append(pop[idx].copy())
        if len(offspring) == POPULATION_SIZE:
            break
    return offspring


def update_best(best, pop, strict, Fy, G, need, alpha):
    if not np.any(strict > -1e11):
        return best
    i = int(np.argmax(strict))
    if best is None or strict[i] > best["eta"]:
        return {"eta": float(strict[i]), "evaluation": C.evaluation_count(),
                "d": float(pop[i][0]), "w": float(pop[i][1]), "n1": float(pop[i][2]), "R": float(pop[i][3]),
                "Fy": float(Fy[i]), "G": float(G[i]), "Fy_need_sf": float(C.SAFETY_FACTOR * need[i]),
                "alpha_deg": float(alpha[i] * 180 / math.pi)}
    return best


def run_one(ratio, seed, initial, model, scaler_x, scaler_y, run_dir, budget):
    C.reset_evaluation_accounting(budget)
    set_seed(seed + 1_000_000)
    pop = [x.copy() for x in initial]
    best = None
    generation = 0
    rows = []
    started = time.time()
    strict, Fy, G, need, alpha = evaluate_population(pop, model, scaler_x, scaler_y)
    best = update_best(best, pop, strict, Fy, G, need, alpha)
    initial_spread = C.population_spread(pop)
    rows.append([C.evaluation_count(), 0, best["eta"] if best else np.nan, 1.0])
    while C.evaluation_count() < budget and generation < MAX_GENERATIONS_SAFETY:
        generation += 1
        eps = C.epsilon_at_gen(generation)
        relaxed = fits_from_predictions(Fy, G, need, eps)
        n_de = int(round(POPULATION_SIZE * ratio))
        n_ga = POPULATION_SIZE - n_de
        next_pop, exhausted = de_component(pop, Fy, G, need, n_de, model, scaler_x, scaler_y, eps)
        if not exhausted:
            ga_children, exhausted = ga_component(pop, relaxed, Fy, need, n_ga, model, scaler_x, scaler_y, eps)
            next_pop.extend(ga_children)
        next_pop = fill_with_survivors(next_pop, pop, relaxed, Fy, G, need, eps)
        try:
            strict, Fy, G, need, alpha = evaluate_population(next_pop, model, scaler_x, scaler_y)
        except C.EvaluationBudgetExhausted:
            break
        pop = next_pop
        best = update_best(best, pop, strict, Fy, G, need, alpha)
        rows.append([C.evaluation_count(), generation, best["eta"] if best else np.nan,
                     C.population_spread(pop) / max(initial_spread, 1e-12)])
        if exhausted:
            break
    history = pd.DataFrame(rows, columns=["evaluation", "generation", "best_eta", "relative_diversity"])
    result = {"de_ratio": ratio, "ga_ratio": 1.0 - ratio, "seed": seed,
              "evaluations_used": C.evaluation_count(), "generations": generation,
              "elapsed_seconds": time.time() - started, "final_best_eta": np.nan if best is None else best["eta"],
              **{f"repair_{key}": value for key, value in C.REPAIR_STATS.items()}}
    if best:
        result.update({f"best_{key}": value for key, value in best.items()})
    run_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(run_dir / "history_by_evaluation.csv", index=False, encoding="utf-8")
    (run_dir / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result, history


def locf(history, checkpoints, column):
    x = history.evaluation.to_numpy()
    y = history[column].to_numpy(dtype=float)
    return y[np.maximum(np.searchsorted(x, checkpoints, side="right") - 1, 0)]


def save_figure(fig, output_root: Path, stem: str) -> None:
    """Save a tight PDF for LaTex and a high-resolution PNG for inspection."""
    for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(output_root / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=0.02, **kwargs)
    plt.close(fig)


def ratio_color_map(ratios):
    return {ratio: color for ratio, color in zip(ratios, plt.cm.viridis(np.linspace(0.05, 0.95, len(ratios))))}


def make_figures(curves, metrics, ratios, output_root: Path):
    """Export convergence, diversity, and their two-dimensional trade-off separately."""
    colors = ratio_color_map(ratios)
    curve_ratios = [ratio for ratio in CURVE_DISPLAY_RATIOS if ratio in ratios]

    def plot_curves(selected_ratios, value_column, ylabel, stem):
        fig, axis = plt.subplots(figsize=(6.0, 4.1))
        for ratio in selected_ratios:
            group = curves[curves.de_ratio == ratio].pivot(
                index="evaluation", columns="seed", values=value_column
            )
            x = group.index.to_numpy()
            axis.plot(x, group.median(axis=1), color=colors[ratio], label=fr"$p_{{\mathrm{{DE}}}}={ratio:g}$")
            axis.fill_between(
                x,
                group.quantile(0.25, axis=1),
                group.quantile(0.75, axis=1),
                color=colors[ratio],
                alpha=0.12,
            )
        axis.set(xlabel="Surrogate evaluations", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
        save_figure(fig, output_root, stem)

    plot_curves(curve_ratios, "best_eta", "Convergence", "convergence")
    plot_curves(curve_ratios, "relative_diversity", "Diversity", "diversity")
    plot_curves(ratios, "best_eta", "Convergence", "convergence_all_ratios")
    plot_curves(ratios, "relative_diversity", "Diversity", "diversity_all_ratios")

    fig, axis = plt.subplots(figsize=(5.6, 4.3))
    for ratio in ratios:
        group = metrics[metrics.de_ratio == ratio]
        xm, x1, x3 = group.regret_auc.median(), group.regret_auc.quantile(0.25), group.regret_auc.quantile(0.75)
        ym, y1, y3 = group.diversity_auc.median(), group.diversity_auc.quantile(0.25), group.diversity_auc.quantile(0.75)
        axis.errorbar(xm, ym, xerr=[[xm-x1], [x3-xm]], yerr=[[ym-y1], [y3-ym]], fmt="o", color=colors[ratio], capsize=3)
        axis.annotate(f"{ratio:g}", (xm, ym), xytext=(5, 5), textcoords="offset points")
    axis.set(xlabel=r"Convergence ($\downarrow$)", ylabel=r"Diversity ($\uparrow$)")
    axis.ticklabel_format(axis="x", style="sci", scilimits=(-3, -3), useMathText=True)
    axis.grid(alpha=0.25)
    save_figure(fig, output_root, "convergence_diversity_tradeoff")


def postprocess(results, histories, budget, checkpoint_step, output_root: Path, ratios, make_figures_flag: bool):
    reference = float(np.nanmax([result["final_best_eta"] for result in results]))
    target = reference * (1.0 - TARGET_RELATIVE_GAP)
    checkpoints = np.arange(POPULATION_SIZE, budget + 1, checkpoint_step)
    if checkpoints[-1] != budget:
        checkpoints = np.append(checkpoints, budget)
    metrics, curve_rows = [], []
    for result, history in zip(results, histories):
        eta = locf(history, checkpoints, "best_eta")
        diversity = locf(history, checkpoints, "relative_diversity")
        regret = np.maximum(0.0, (reference - eta) / abs(reference))
        regret_auc = float(np.trapezoid(regret, checkpoints) / (checkpoints[-1] - checkpoints[0]))
        diversity_auc = float(np.trapezoid(diversity, checkpoints) / (checkpoints[-1] - checkpoints[0]))
        hit = np.flatnonzero(eta >= target)
        metrics.append({**result, "eta_reference": reference, "eta_target": target, "eta_at_budget": eta[-1],
                        "regret_auc": regret_auc, "diversity_auc": diversity_auc, "diversity_at_budget": diversity[-1],
                        "target_hit": bool(hit.size), "evaluations_to_target": checkpoints[hit[0]] if hit.size else np.nan})
        curve_rows.extend({"de_ratio": result["de_ratio"], "seed": result["seed"], "evaluation": evaluation,
                           "best_eta": best_eta, "relative_diversity": spread}
                          for evaluation, best_eta, spread in zip(checkpoints, eta, diversity))
    metrics, curves = pd.DataFrame(metrics), pd.DataFrame(curve_rows)
    metrics.to_csv(output_root / "metrics_by_run.csv", index=False, encoding="utf-8")
    curves.to_csv(output_root / "curves_at_common_checkpoints.csv", index=False, encoding="utf-8")
    summary = metrics.groupby("de_ratio").agg(
        runs=("seed", "count"), eta_median=("eta_at_budget", "median"), eta_mean=("eta_at_budget", "mean"),
        eta_std=("eta_at_budget", "std"), hit_rate=("target_hit", "mean"),
        target_evals_median=("evaluations_to_target", "median"), regret_auc_median=("regret_auc", "median"),
        diversity_auc_median=("diversity_auc", "median"), final_diversity_median=("diversity_at_budget", "median")).reset_index()
    summary.to_csv(output_root / "summary_by_ratio.csv", index=False, encoding="utf-8")
    repair_columns = ["repair_attempts", "repair_line_attempts", "repair_line_successes",
                      "repair_gaussian_attempts", "repair_gaussian_successes",
                      "repair_gaussian_failures", "repair_repair_extra_evaluations"]
    available_repair_columns = [column for column in repair_columns if column in metrics.columns]
    if available_repair_columns:
        repair_summary = metrics.groupby("de_ratio")[available_repair_columns].sum().reset_index()
        if "repair_line_attempts" in repair_summary:
            repair_summary["line_success_rate"] = np.where(
                repair_summary["repair_line_attempts"] > 0,
                repair_summary["repair_line_successes"] / repair_summary["repair_line_attempts"], np.nan)
        if "repair_gaussian_attempts" in repair_summary:
            repair_summary["gaussian_success_rate"] = np.where(
                repair_summary["repair_gaussian_attempts"] > 0,
                repair_summary["repair_gaussian_successes"] / repair_summary["repair_gaussian_attempts"], np.nan)
        repair_summary.to_csv(output_root / "repair_diagnostics_by_ratio.csv", index=False, encoding="utf-8")
    (output_root / "reference_and_target.json").write_text(json.dumps({"reference": reference, "target": target}, indent=2), encoding="utf-8")
    if make_figures_flag:
        make_figures(curves, metrics, ratios, output_root)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS), help="Number of consecutive seeds starting at 2025.")
    parser.add_argument("--ratios", type=float, nargs="+", default=DEFAULT_RATIOS)
    parser.add_argument("--checkpoint-step", type=int, default=DEFAULT_CHECKPOINT_STEP)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--aggregate-input-dirs", type=Path, nargs="+", default=None,
                        help="Merge independently completed ratio-study directories into one result directory.")
    parser.add_argument("--smoke", action="store_true", help="Run a small three-ratio validation study.")
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args()


def write_study_notes(output_root: Path) -> None:
    """Record metric definitions beside every result directory."""
    notes = """# Ratio-study metric definitions

All ratios use the same population size, shared initial population for a given
seed, and the same budget of unique surrogate evaluations.

## Convergence

At each common evaluation checkpoint, the best strict-feasible objective is
stored as eta(b). The pooled terminal reference is eta_ref, and the normalized
regret is r(b) = max(0, (eta_ref - eta(b)) / abs(eta_ref)). For checkpoints
b_0, ..., b_M, the reported convergence score is the trapezoidal average

    regret_auc = sum_{j=0}^{M-1} (b_{j+1}-b_j) [r(b_j)+r(b_{j+1})] / (2(b_M-b_0)).

Smaller regret_auc is better. The convergence curve shows the run-wise median
of eta(b), with the interquartile range shaded.

## Diversity

For population X at a checkpoint, each design variable is normalized to its
allowed interval. Diversity is the root-mean-square deviation from the
population mean over all individuals and variables, divided by its initial
value. diversity_auc uses the same trapezoidal average as above. Larger
diversity_auc indicates that spread was retained for longer. The diversity
curve shows the run-wise median and interquartile range.

## Trade-off plot

Each DE ratio contributes one point: the median regret_auc on the horizontal
axis and the median diversity_auc on the vertical axis. Horizontal and vertical
error bars span the corresponding interquartile ranges. Thus, lower and more
leftward means faster convergence, whereas higher means greater retained
diversity.
"""
    (output_root / "metric_definitions.md").write_text(notes, encoding="utf-8")


def main():
    args = parse_args()
    if args.aggregate_input_dirs:
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_root = args.output_dir or SCRIPT_DIR / "runs" / f"ratio_study_aggregate_{timestamp}"
        output_root.mkdir(parents=True, exist_ok=False)
        write_study_notes(output_root)
        results, histories, ratios = [], [], []
        for input_dir in args.aggregate_input_dirs:
            raw = pd.read_csv(input_dir / "raw_run_summary.csv")
            ratios.extend(raw.de_ratio.unique().tolist())
            for result in raw.to_dict("records"):
                name = f"DE_{result['de_ratio']:.2f}_GA_{result['ga_ratio']:.2f}".replace(".", "p")
                history_path = input_dir / name / f"seed_{int(result['seed'])}" / "history_by_evaluation.csv"
                results.append(result)
                histories.append(pd.read_csv(history_path))
        if not results:
            raise ValueError("No completed runs were found in the supplied input directories.")
        ratios = sorted(set(float(ratio) for ratio in ratios))
        configuration = {"aggregated_input_directories": [str(path) for path in args.aggregate_input_dirs],
                         "de_ratios": ratios, "number_of_runs": len(results), "budget": args.budget,
                         "checkpoint_step": args.checkpoint_step}
        (output_root / "experiment_configuration.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
        pd.DataFrame(results).to_csv(output_root / "raw_run_summary.csv", index=False, encoding="utf-8")
        summary = postprocess(results, histories, args.budget, args.checkpoint_step, output_root, ratios, not args.no_figures)
        print(f"Completed aggregation. Results: {output_root.resolve()}")
        print(summary.to_string(index=False))
        return
    if args.smoke:
        args.budget, args.seeds, args.ratios, args.checkpoint_step = min(args.budget, 1500), min(args.seeds, 2), [0.0, 0.25, 1.0], min(args.checkpoint_step, 100)
    if args.budget <= POPULATION_SIZE:
        raise ValueError(f"Budget must exceed the initial population size ({POPULATION_SIZE}).")
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = args.output_dir or SCRIPT_DIR / "runs" / f"ratio_study_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=False)
    write_study_notes(output_root)
    configuration = {"model_dir": str(DEFAULT_MODEL_DIR), "weights": MODEL_WEIGHTS, "de_ratios": args.ratios,
                     "seed_start": 2025, "number_of_seeds": args.seeds, "population_size": POPULATION_SIZE,
                     "budget": args.budget, "checkpoint_step": args.checkpoint_step, "target_relative_gap": TARGET_RELATIVE_GAP,
                     "de_variant": "DE/rand/1/bin", "de_scale_factor": DE_SCALE_FACTOR,
                     "de_crossover_rate": DE_CROSSOVER_RATE}
    (output_root / "experiment_configuration.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    scaler_x, scaler_y = C.load_scalers(str(DEFAULT_MODEL_DIR))
    model = C.load_model(str(DEFAULT_MODEL_DIR), MODEL_WEIGHTS, C.activation)
    results, histories = [], []
    seeds = list(range(2025, 2025 + args.seeds))
    total, completed = len(seeds) * len(args.ratios), 0
    for seed in seeds:
        initial = shared_initial_population(seed)
        np.save(output_root / f"shared_initial_population_seed_{seed}.npy", np.asarray(initial))
        for ratio in args.ratios:
            completed += 1
            print(f"[{completed}/{total}] seed={seed}, p_DE={ratio:g}")
            name = f"DE_{ratio:.2f}_GA_{1.0-ratio:.2f}".replace(".", "p")
            result, history = run_one(ratio, seed, initial, model, scaler_x, scaler_y, output_root / name / f"seed_{seed}", args.budget)
            results.append(result); histories.append(history)
    pd.DataFrame(results).to_csv(output_root / "raw_run_summary.csv", index=False, encoding="utf-8")
    summary = postprocess(results, histories, args.budget, args.checkpoint_step, output_root, args.ratios, not args.no_figures)
    print(f"Completed. Results: {output_root.resolve()}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
