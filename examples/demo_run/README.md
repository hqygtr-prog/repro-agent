# Demo Run Artifacts (Sanitized)

This folder contains a **sanitized snapshot** of a successful ReproAgent run on:

**Paper:** *Finding Time Series Anomalies using Granular-ball Vector Data Description* (GBOC)

The paper PDF, official repository source code, and dataset files are **not** included in this GitHub repository. Only analysis summaries, runtime status, metrics, and a short log timeline are committed here.

## Contents

| Path | Description |
|------|-------------|
| `planning/` | Planning-stage JSON summaries (paper, repo, consistency, experiment plan) |
| `runtime/runtime_summary.json` | Agent execution summary (smoke + main passed) |
| `runtime/smoke_test_status.json` | Slim smoke-test status (no full stdout dump) |
| `runtime/main_experiment_status.json` | Slim main-experiment status |
| `results/metrics.csv` | Numerical evaluation metrics from the reproduced run |
| `logs/run_timeline.log` | Short timeline log excerpt |

## How to use

- Browse these files to understand what ReproAgent produces.
- Your own runs will write fresh artifacts under `outputs/` and `workspaces/` (both gitignored).

## Note on method names

Planning summaries may reference a **public paper method name** from the analysis step.
This does **not** include the paper PDF, official repo source code, or dataset files.
