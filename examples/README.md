# ReproAgent Example Workflow

This example shows how to run ReproAgent end-to-end using **generic local paths**.

> **Important:** ReproAgent does not download papers, repos, or datasets. You must prepare all inputs locally before running the workflow.

---

## Recommended Local Layout

```text
ReproAgent/
├── paper/your_paper.pdf
├── repo/official_repo/
│   ├── README.md
│   ├── requirements.txt
│   └── main.py
└── datasets/
    └── benchmark_subset/
        ├── sample_001.csv
        └── sample_002.csv
```

These folders are **gitignored**. Only README + `.gitkeep` are committed.

---

## Sanitized Demo Artifacts

See [`demo_run/README.md`](demo_run/README.md) for a committed snapshot of:

- planning JSON summaries
- runtime success summary
- slim smoke/main status files
- `results/metrics.csv`
- short log timeline

No private PDFs, datasets, or absolute local paths are included.

---

## Step-by-Step Workflow

### 1. Install and Launch

```bash
cd ReproAgent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # fill in LLM API settings
streamlit run app.py
```

### 2. Paper Parsing

- Input: `./paper/your_paper.pdf`
- Action: click **Parse Paper**
- Output: `outputs/paper_summary/paper_summary.json`

### 3. Repo Scanning

- Input: `./repo/official_repo`
- Action: click **Scan Repo**
- Output: `outputs/repo_summary/repo_analysis.json`

### 4. Paper–Repo Consistency Check

- Inputs: paper + repo summary JSON
- Output: `outputs/consistency_check/consistency_report.json`

### 5. Dataset Scanning

- Input: `./datasets`
- Outputs under `outputs/experiment_plans/`

### 6. Experiment Plan Generation

- Output: `outputs/experiment_plans/experiment_plan.json`

### 7. Workspace Runtime

Use **Reproduction Pipeline** or **Workspace Runtime**:

1. Create / Load workspace
2. Setup Environment
3. Generate Scripts
4. Run Smoke Test
5. Run Main Experiments

Runtime artifacts are written under `workspaces/<project>_<timestamp>/`.

### 8. Reproduction Report

- Input result path: `./workspaces/<project>/repo/eval` or similar
- Output: `outputs/reports/reproduction_report.md`

---

## Expected Artifact Tree (After a Real Run)

```text
outputs/                         # gitignored
├── paper_summary/
├── repo_summary/
├── consistency_check/
├── experiment_plans/
├── logs/
└── reports/

workspaces/                      # gitignored
└── repro_project_<timestamp>/
    ├── outputs/runtime_summary.json
    ├── generated_scripts/
    ├── logs/
    └── repo/                    # experiment metrics may appear here
```

Compare with the committed demo under `examples/demo_run/`.
