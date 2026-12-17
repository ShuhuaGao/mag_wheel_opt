# Ratio-study metric definitions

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
