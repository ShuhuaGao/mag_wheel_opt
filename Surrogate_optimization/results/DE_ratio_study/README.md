# DE/GA Ratio Study

This directory contains the public, aggregate outputs used for the DE/GA mixing-ratio discussion in the revised paper.

## Experiment

- DE ratios: 0, 0.15, 0.25, 0.50, 0.75, and 1
- Independent runs per ratio: 30
- Unique surrogate-evaluation budget per run: 10,000
- Common evaluation checkpoint interval: 100
- Shared initial population across ratios for each random seed

The experiment source code is available in [run_gade_ratio_study.py](../../run_gade_ratio_study.py).

## Figures

- convergence.pdf and convergence.png: representative convergence curves for pure GA, the adopted hybrid, and pure DE.
- diversity.pdf and diversity.png: representative diversity curves for pure GA, the adopted hybrid, and pure DE.
- convergence_all_ratios.pdf and convergence_all_ratios.png: convergence curves for all tested ratios.
- diversity_all_ratios.pdf and diversity_all_ratios.png: diversity curves for all tested ratios.
- convergence_diversity_tradeoff.pdf and convergence_diversity_tradeoff.png: median convergence-diversity summary with interquartile-range error bars.

The PDF files are vector exports for publication, and the PNG files are high-resolution preview exports.

## Supporting Documentation

- experiment_configuration.json: aggregate experiment settings.
- metric_definitions.md: definitions and interpretation of the convergence and diversity metrics.

Only aggregate visual results and experiment documentation are published here.

