# Surrogate-Assisted Optimal Design of Halbach Magnetic Wheels for Tubular Steel Structure Inspection Robots

This repository implements a surrogate-based optimization workflow for a magnetic-adhesion climbing robot wheel.  
High-fidelity samples are generated with COMSOL, a deep learning surrogate (FT-Transformer) is trained on these samples, and a hybrid GA–DE optimizer searches for designs that maximize the adhesion-to-weight ratio $F_{\text{m}} / G_0$ under safety constraints. Final candidate designs are then validated again in COMSOL.

---

## 1. Directory Structure

- `COMSOL_FEM/`
  - `lhs_generate_and_save.m`  
    Generate the FEM dataset using Latin Hypercube Sampling (LHS) in COMSOL/MATLAB.
  - `filter.m`  
    Filter and clean the raw dataset (e.g., remove invalid points, enforce basic bounds/consistency).
  - `evaluate_individual.m`  
    Evaluate a single wheel design in COMSOL and return the vertical magnetic force $F_y$, the total gravity $G$, and their ratio $F_y / G$.
  - `compute_total_gravity.m`  
    Analytic computation of the total gravity of the wheel (16 sector magnets plus a circular support ring).
  - `testindividual.m`  
    Validate a specific design (set of design variables) in COMSOL to check the surrogate/optimizer results.
  - `model/wheel.mph`
    COMSOL model for the magnetic wheel.

- `Surrogate_optimization/`
  - `ft_transformer_tabular_plus.py`  
    Train the FT-Transformer surrogate model (regressing from design variables to \(F_y\), \(G\), and \(F_y/G\)).
    The script saves the trained weights and scalers for later use.
  - `optimize_ft_transformer_plus.py`  
    Run the hybrid GA–DE algorithm using the trained surrogate model to maximize \(F_y/G\) under constraints.
    Produces CSV logs and convergence/diversity figures.
  - `predict_ft_transformer_plus.py`  
    Load a trained surrogate and scalers, then make a single-point prediction for a given design.
  - `run_gade_ratio_study.py`  
    Run the fixed-budget GA–DE mixing-ratio study, aggregate repeated runs, and export the convergence/diversity figures.
  - `run_landscape_study.py`  
    Numerical studies for landscape characterization: multistart derivative-free local searches over the strict-feasible surrogate landscape (`landscape`), and a paired fixed-budget comparison of the solver with epsilon annealing enabled vs. disabled (`epsilon`).
  - `run_mu_sensitivity_study.py`  
    Controlled friction-coefficient sensitivity study: for each random seed, all friction coefficients start from the same initial population and receive the same unique-surrogate-evaluation budget; reports the best strictly feasible design per coefficient.
  - `multiscale_neighborhood_sensitivity.py` - Perform multi-scale sensitivity analysis around the selected design by sampling joint neighborhoods at +/-2%, +/-5%, and +/-10%, retaining strictly feasible samples, summarizing the adhesion-to-weight ratio, and generating violin plots.
  - `benchmarks/`  
    Comparative surrogate and computational-cost benchmark scripts accompanying the paper.
    - `benchmark_conventional_surrogates.py`  
      Benchmarks conventional engineering surrogates (GPR/Kriging, smoothed RBF, and standard MLP) under the same 80/10/10 train/validation/test protocol and validation-only hyperparameter tuning; saves metrics and timings to `results_conventional_surrogates.json`.
    - `benchmark_optimization_cost.py`  
      Measures three-stage computational costs for Chebyshev polynomial fitting + Dung Beetle Optimizer (DBO) and one-factor-at-a-time (OFAT) parametric sweeps on the shared 5,490-sample dataset.
  - `reliability_analysis/`  
    Safety-constraint boundary reliability and uncertainty-audit scripts accompanying the paper.
    - `audit_boundary_reliability.py`  
      Audits prediction accuracy and unsafe over-prediction quantiles of the deployed FT-Transformer checkpoint (`runs/ft_transformer_plus/model.pt`) across two-sided safety-constraint boundary bands (`|m| <= 5 N`, `<= 10 N`), evaluates full-test and in-band feasibility-classification accuracy under optional safety buffers `Delta_sur`, re-runs 5-seed buffered hybrid GA–DE optimization, and saves structured metrics to `results_boundary_reliability.json`.
    - `analyze_safety_factor_margin.py`  
      Computes 5,490-sample COMSOL safety-factor statistics, runs 5-seed coupled-constraint GA–DE re-optimization sweeps over $SF \in \{1.50, 1.75, 2.00, 2.10, 2.25, 2.50, 3.00\}$ plus a max-$SF$ search on the deployed FT-Transformer checkpoint, evaluates everyday non-worst-case operating safety factors, performs prototype-anchored joint adverse operational scenario checks, and saves structured outputs to `results_safety_factor_margin.json`.
    - `analyze_mc_uncertainty.py`  
      Performs post-hoc single-factor failure-threshold checks and illustrative multi-source Monte Carlo reliability evaluations ($N_{\mathrm{MC}} = 200{,}000$, exact truncated Gaussian sampling strictly honoring $R_{\text{p}} \ge 100\text{ mm}$) at the fabricated assembled prototype $\mathbf{x}^\star$ across rated, multi-pipe/uniform-angle, and friction-degraded scenarios (covering friction, CoM height, pipe radius, Fig. 10(b) gap attenuation, material/mass tolerances, rolling ripple, cycle scatter, additive low-speed translational dynamics, and sample-wise centrifugal unloading), computes exact one-sided 95% Clopper–Pearson failure-probability upper bounds and first-order linear sensitivity ($R^2$) rankings of $\ln SF_{\mathrm{realized}}$, and saves structured outputs to `results_mc_uncertainty.json`.
  - `data/`  
    FEM training datasets (e.g., `lhs_dynamic_incremental-2mm_filtered.csv`).
  - `results/`
    Public aggregate results accompanying the paper.
    - `DE_ratio_study/`
      High-resolution convergence and diversity figures for the representative and all-ratio comparisons, the convergence–diversity trade-off figure, experiment configuration, and metric definitions.

---

## 2. Prerequisites

### COMSOL / MATLAB side

- MATLAB (with access to COMSOL via LiveLink or equivalent API)
- COMSOL Multiphysics model configured for the magnetic wheel
- Ability to run `.m` scripts that drive COMSOL simulations:
  - `lhs_generate_and_save.m`
  - `filter.m`
  - `evaluate_individual.m`
  - `compute_total_gravity.m`
  - `testindividual.m`

### Python side

- [uv](https://docs.astral.sh/uv/) as the project/dependency manager
- Python 3.14 (downloaded and managed automatically by uv)
- All Python dependencies are declared in `pyproject.toml` at the repository root, including a
  **GPU-enabled PyTorch build** (CUDA 13.0 wheels from the PyTorch `cu130` index, compatible with
  CUDA 13.3 drivers). See the PyTorch integration guide:
  <https://docs.astral.sh/uv/guides/integration/pytorch/#using-a-pytorch-index>

Set up the environment from the repository root:

```bash
uv sync
```

Run any script from the repository root (the environment is created/updated automatically):

```bash
# Train the FT-Transformer surrogate
uv run python Surrogate_optimization/ft_transformer_tabular_plus.py

# Run the hybrid GA–DE optimization with the trained surrogate
uv run python Surrogate_optimization/optimize_ft_transformer_plus.py

# GA–DE mixing-ratio study (fixed budget, aggregate repeated runs, export figures)
uv run python Surrogate_optimization/run_gade_ratio_study.py

# Landscape characterization and epsilon-annealing comparison
uv run python Surrogate_optimization/run_landscape_study.py all

# Friction-coefficient sensitivity study (default mu = 0.25, 0.30, 0.35, 0.40, 0.45)
uv run python Surrogate_optimization/run_mu_sensitivity_study.py

# Conventional engineering surrogate benchmarks (GPR/Kriging, RBF, MLP)
uv run --with numpy --with pandas --with scipy --with scikit-learn python Surrogate_optimization/benchmarks/benchmark_conventional_surrogates.py

# Computational-cost benchmark (Chebyshev + DBO and OFAT parametric sweep)
uv run --with numpy --with pandas python Surrogate_optimization/benchmarks/benchmark_optimization_cost.py

# Constraint-boundary surrogate reliability audit and buffered GA–DE re-optimization
uv run python Surrogate_optimization/reliability_analysis/audit_boundary_reliability.py

# Safety-factor feasibility sweep, operating-regime margins, and prototype-anchored scenario check
uv run python Surrogate_optimization/reliability_analysis/analyze_safety_factor_margin.py

# Post-hoc multi-source Monte Carlo uncertainty and sensitivity check at x*
uv run python Surrogate_optimization/reliability_analysis/analyze_mc_uncertainty.py
```

