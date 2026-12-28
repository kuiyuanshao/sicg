# SICG

Sample Imputation via Conditional Generative Adversarial Networks for regression inference under two-phase sampling.
This repository contains the method, simulation studies, a clinical case study,
ablation experiments and selected results for the SICG paper.

## Layout

| Directory | Contents |
| --- | --- |
| `src/sicg/` | Python implementation and hyperparameter tuner. |
| `experiments/nutrition/` | Nutrition simulations with Gaussian and binomial analysis models. |
| `experiments/survival/` | Cox model simulations with covariate error and combined outcome/covariate error. |
| `experiments/vccc/` | Vanderbilt Comprehensive Care Clinic case study. |
| `experiments/ablation/` | SICG architecture, loss and imputation-uncertainty experiments. |
| `experiments/runtime_benchmark/` | Local single-replicate runtime benchmark for the comparators. |
| `benchmarks/` | GAIN and TabCSDI implementations. |
| `R/` | Shared estimation, evaluation, tuning and table helpers. |

## Experiments

The numbered scripts cover data preparation, validation sampling, imputation,
and result extraction. Each study runs SICG with `03_run_simulation_sicg.py`,
with a matching Slurm script.

Comparators include MICE-PMM, MICE-RF, mixgb, generalised raking, GAIN and TabCSDI,
with validated-data, unvalidated-data, complete-case and IPW analyses where implemented.
The nutrition study also retains its oracle runner.

Run `analysis.R` in a method folder under `comparisons_tuning/` to record how its settings
were chosen. It reads the saved search results and writes `*_selection.csv`, with one row
per parameter, and `*_candidates.csv`, with the trials behind the choice.
`experiments/ablation/analysis.R` writes the same files for the ablation searches.

## Installation

```bash
python -m pip install -e .
```

Each study provides an R package setup script. Run study scripts from their
study directory, ablations from `experiments/ablation`, and comparator tuning
scripts from their respective subdirectories. On NeSI, CPU Python Slurm scripts
default to `/nesi/nobackup/uoa04264/sird-laplace-venv`. Set `VIRTUAL_ENV_PATH`
to use another environment. The GPU tuning script requires `VIRTUAL_ENV_PATH`
to point to a CUDA-enabled Python environment.

## Results

Each study's `simulations/results/` directory contains selected result exports.
Source datasets and completed imputations are required to regenerate analyses.

## License

MIT. See `LICENSE`.
