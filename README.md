# ReproAgent

**ReproAgent is not a general coding agent. It is a research workflow agent for minimal reproducible experiments of AI/ML papers.**

ReproAgent helps researchers turn a local paper PDF, official code repository, and dataset folder into a structured, auditable minimal-reproduction workflow — from paper/repo alignment checks to smoke-test planning, safe command execution, log diagnosis, and final reproduction reports.

---

## Motivation

Reproducing top-tier AI/ML papers is rarely “just run `python train.py`”. In practice, researchers must:

- extract the **main experiment** from a long paper,
- verify whether the **official repo** actually matches the paper,
- choose a **minimal dataset subset** for smoke testing,
- diagnose failed runs from messy logs,
- and document what was reproduced vs. what was not.

General coding agents can edit files, but they are not designed for this **research reproduction lifecycle**. ReproAgent fills that gap.

---

## Why ReproAgent

| Pain Point | ReproAgent Response |
|------------|---------------------|
| Paper says one thing, repo implements another | Paper–repo consistency check with repo-first policy |
| Full benchmark reproduction is too expensive | Minimal main-experiment selection |
| Unsafe autonomous command execution | Whitelisted commands + explicit user confirmation |
| Reproduction effort is hard to document | Structured JSON artifacts + Markdown/LaTeX reports |

---

## Difference from Claude Code / Codex

| Dimension | General Coding Agents (Claude Code, Codex, etc.) | ReproAgent |
|-----------|---------------------------------------------------|------------|
| Primary goal | Write/refactor/debug code broadly | Orchestrate **AI/ML paper reproduction workflow** |
| Inputs | Repository + natural language tasks | **Paper PDF + local repo + local dataset** |
| Reproduction scope | Not specialized for experiment reproduction | Focused on **minimal main experiment** |
| Paper–repo alignment | Not a first-class step | Core **consistency check** module |
| Dataset strategy | Not specialized | Scans local datasets and selects **smoke-test files** |
| Command execution | Often broad shell access | **Restricted safe executor** with manual confirmation |
| Deliverables | Code changes, patches, answers | `paper_summary.json`, `repo_analysis.json`, `experiment_plan.json`, logs, `reproduction_report.md` |

ReproAgent complements general coding agents: it is a **domain-specific research workflow agent**, not a replacement IDE assistant.

---

## Key Features

- **Paper parsing** — extract method, datasets, metrics, and main experiments from local PDFs
- **Repo scanning** — detect entry scripts, configs, dependencies, and likely run commands
- **Paper–repo consistency check** — compare paper claims against repo evidence
- **Dataset scanning** — group local files and recommend smoke-test samples
- **Experiment planning** — generate smoke-test and main-experiment command candidates
- **Generated training scripts** — when no ready-to-run entry exists, create scripts under `workspace/generated_scripts/`
- **Workspace runtime execution** — isolated workspace + venv + command logging
- **Log diagnosis** — classify failures (dependency/path/CUDA/format/etc.) and suggest fixes
- **Report generation** — produce Markdown report, metrics summary, and LaTeX table draft

---

## System Workflow

```text
Paper PDF + Local Repo + Local Dataset
        │
        ▼
  Paper Parsing
        │
        ▼
  Repo Scanning
        │
        ▼
  Paper-Repo Consistency Check
        │
        ▼
  Dataset Scanning
        │
        ▼
  Smoke Test Plan
        │
        ▼
  Main Experiment Plan
        │
        ▼
  Workspace Runtime + Generated Scripts
        │
        ▼
  Command Execution + Log Diagnosis
        │
        ▼
  Reproduction Report
```

Each stage writes structured artifacts under `outputs/` for inspection, debugging, and resume/demo presentation.

### Generated Training Scripts

ReproAgent does not assume that an official repository provides a ready-to-run training script.
When no executable training entry is found, ReproAgent creates its own generated scripts under
`workspace/generated_scripts/` to organize smoke tests and minimal reproduction experiments.

Script generation follows a conservative decision policy:

| Case | Condition | Action |
|------|-----------|--------|
| A | Official entry detected (`train.py`, `main.py`, `scripts/*.py`, etc.) | Generate wrapper scripts that call the official entry |
| B | No entry, but model + dataset modules detected | Generate `smoke_test_generated.py` and `train_generated.py` |
| C | Model modules only | Generate `module_import_test.py` only |
| D | No reliable modules | Generate `repo_diagnosis_report.md` and mark `manual_check_required` |

All generated scripts write logs to `workspace/logs/` and outputs to `workspace/outputs/`.
The original repository is never modified.

---

## Project Structure

```text
ReproAgent/
├── app.py                      # Streamlit UI entry
├── agents/                     # workflow agents
├── tools/                      # scanners, workspace, command runner, etc.
├── config/                     # settings + prompt templates
├── paper/                      # user PDFs (gitignored)
├── repo/                       # user official repo clone (gitignored)
├── datasets/                   # user datasets (gitignored)
├── examples/
│   ├── README.md
│   └── demo_run/               # sanitized demo artifacts (committed)
├── outputs/                    # generated on run (gitignored)
├── workspaces/                 # isolated runtime workspaces (gitignored)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### What gets committed vs. gitignored

| Committed to GitHub | Gitignored (local only) |
|---------------------|-------------------------|
| Source code (`agents/`, `tools/`, `app.py`) | `.env` and API keys |
| `examples/demo_run/` sanitized results | `paper/`, `repo/`, `datasets/` contents |
| `.env.example`, docs | `outputs/`, `workspaces/`, `*.log` |
| Empty `paper/`, `repo/`, `datasets/` README | `venv/`, `repro_env/`, legacy local clone folders |

---

## Prepare Your Local Inputs (Before Running)

1. Put your PDF at `./paper/your_paper.pdf`
2. Clone the official repository into `./repo/official_repo/`
3. Put datasets under `./datasets/`
4. Copy and configure LLM credentials:

```bash
cp .env.example .env
```

5. Launch:

```bash
streamlit run app.py
```

Use these default-relative paths in the UI:

| Field | Example |
|-------|---------|
| `paper_pdf_path` | `./paper/your_paper.pdf` |
| `local_repo_path` | `./repo/official_repo` |
| `local_dataset_path` | `./datasets` |

---

## Installation

```bash
git clone https://github.com/your-username/ReproAgent.git
cd ReproAgent

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env             # optional, for LLM provider integration
```

Requirements:

- Python 3.10+
- Local paper PDF, official repo, and dataset prepared by the user

---

## Environment Configuration

ReproAgent reads LLM and runtime settings from a local `.env` file via `python-dotenv`.

**Important:**

1. Do **not** edit `.env.example` as your real configuration file. It is a public template only.
2. Copy the template to a private local file:

```bash
cp .env.example .env
```

3. Fill in your real API keys and provider settings in `.env`.
4. `.env` is listed in `.gitignore` and must **never** be committed to GitHub.

### Official API providers

Set the core fields in `.env`:

```bash
LLM_PROVIDER=openai
MODEL_NAME=gpt-5.5
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-your-openai-key
```

You may also store provider-specific keys such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.
If `LLM_API_KEY` is empty, ReproAgent falls back to the matching provider-specific key based on `LLM_PROVIDER`.

### Third-party relay / OpenAI-compatible proxy

Many relay platforms expose an OpenAI-compatible `/v1/chat/completions` endpoint. Configure:

```bash
LLM_PROVIDER=custom
MODEL_NAME=your-model-name
LLM_BASE_URL=https://your-relay-domain.com/v1
LLM_API_KEY=your-relay-api-key
```

For OpenRouter specifically:

```bash
LLM_PROVIDER=openrouter
MODEL_NAME=openai/gpt-4.1
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-your-openrouter-key
```

### Local model server

For vLLM, LM Studio, Ollama, or other local OpenAI-compatible servers:

```bash
LLM_PROVIDER=local
MODEL_NAME=Qwen3-32B
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=EMPTY
```

### Runtime tuning

Optional generation settings:

```bash
MAX_TOKENS=8192
TEMPERATURE=0.2
REQUEST_TIMEOUT=120
```

ReproAgent masks API keys in diagnostic output and does not print raw secrets from `.env`.

---

## Quick Start

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. The app has **four tabs**:

| Tab | Purpose |
|-----|---------|
| **Reproduction Pipeline** | One-click full workflow (Planning + Runtime) |
| **Planning Debug** | Step-by-step planning stages |
| **Workspace Runtime** | Isolated workspace, venv, scripts, smoke/main runs |
| **Command Debug / Developer Tools** | Manual safe command execution for debugging |

---

## Streamlit UI Guide

### Tab 1 — Reproduction Pipeline (recommended for first run)

Fill in four **relative paths** (placeholders only; no absolute local paths required):

| Field | Example |
|-------|---------|
| `project_name` | `repro_project` |
| `paper_pdf_path` | `./paper/your_paper.pdf` |
| `local_repo_path` | `./repo/official_repo` |
| `local_dataset_path` | `./datasets` |

Click **Run Full Reproduction Pipeline**. The agent runs 12 steps in order:

```text
Parse Paper → Scan Repo → Check Consistency → Scan Dataset
→ Generate Experiment Plan → Create Workspace → Setup Environment
→ Generate Scripts → Run Smoke Test → Run Main Experiments
→ Diagnose Logs → Generate Report
```

**Tips**

- Long steps (pip install, training) may take several minutes; watch the terminal or `outputs/runtime.log`.
- Do **not** refresh the browser during a long run; use **Workspace Runtime** to resume if interrupted.

---

### Tab 2 — Planning Debug (step-by-step)

Use when you want to inspect each planning artifact before runtime:

1. **Parse Paper** — `paper_pdf_path` → `outputs/paper_summary/paper_summary.json`
2. **Scan Repo** — `repo_path` → `outputs/repo_summary/repo_analysis.json`
3. **Check Consistency** — compares paper vs repo → `outputs/consistency_check/consistency_report.json`
4. **Scan Dataset** — `dataset_path` → `outputs/experiment_plans/dataset_summary.json`
5. **Generate Experiment Plan** → `outputs/experiment_plans/experiment_plan.json`
6. **Generate Report** — point `result_path` at experiment outputs → `outputs/reports/reproduction_report.md`

---

### Tab 3 — Workspace Runtime (resume / manual control)

Use to continue an existing workspace or run stages individually:

| Field | Example |
|-------|---------|
| `existing_workspace_path` | `./workspaces/repro_project_YYYYMMDD_HHMMSS` |
| `experiment_plan_path` | `./outputs/experiment_plans/experiment_plan.json` |
| `repo_analysis_path` | `./outputs/repo_summary/repo_analysis.json` |
| `dataset_summary_path` | `./outputs/experiment_plans/dataset_summary.json` |

**Typical button sequence**

```text
Load Workspace  →  (skip Setup if venv ready)  →  Generate Scripts
→  Run Smoke Test  →  Run Main Experiments
```

- **Load Workspace** — resume a previous run (do not use **Create Workspace** again unless starting fresh).
- **Create Workspace** — only for a **new** reproduction (copies repo into an isolated workspace).
- Results summary: `workspaces/<project>/outputs/runtime_summary.json`
- Model metrics (repo-specific): often under `workspaces/<project>/repo/eval/` or similar.

---

### Tab 4 — Command Debug / Developer Tools

For developers: manually pick one command from `experiment_plan.json`, confirm the working directory, and execute with safety checks. Prefer **Workspace Runtime** for formal reproduction.

---

## Demo Reproduction Case

We validated ReproAgent on the following **public paper** (PDF and datasets are **not** included in this repository):

| Item | Value |
|------|--------|
| **Paper title** | *Finding Time Series Anomalies using Granular-ball Vector Data Description* |
| **Method** | GBOC (Granular-ball One-Class Network) |
| **Task** | Time series anomaly detection |
| **Strategy** | Official entry wrapper (`main.py`) + minimal smoke-test CSV |

**Reported demo outcome** (see [`examples/demo_run/results/metrics.csv`](examples/demo_run/results/metrics.csv)):

| Metric | Approx. value |
|--------|----------------|
| AUC-ROC | 0.990 |
| AUC-PR | 0.950 |
| VUS-ROC | 0.994 |

**Artifacts in repo** (sanitized, no private paths):

- Planning summaries → [`examples/demo_run/planning/`](examples/demo_run/planning/)
- Runtime status → [`examples/demo_run/runtime/`](examples/demo_run/runtime/)
- Metrics + log timeline → [`examples/demo_run/results/`](examples/demo_run/results/) and [`examples/demo_run/logs/`](examples/demo_run/logs/)

To reproduce locally, obtain the official repository and benchmark datasets yourself, place them under `repo/` and `datasets/`, configure `.env`, then follow the UI guide above.

---

## Example Usage (artifact chain)

See [`examples/README.md`](examples/README.md) for the full walkthrough.

Browse a **sanitized successful run** (safe for GitHub) at [`examples/demo_run/`](examples/demo_run/).

Minimal CLI-style artifact chain:

```text
outputs/paper_summary/paper_summary.json
outputs/repo_summary/repo_analysis.json
outputs/consistency_check/consistency_report.json
outputs/experiment_plans/dataset_summary.json
outputs/experiment_plans/experiment_plan.json
outputs/logs/latest_command_run.log
outputs/reports/reproduction_report.md
```

---

## Current Limitations

ReproAgent is intentionally scoped for research workflow demonstration and minimal reproduction planning:

1. **No automatic web search** — the system does not browse the internet for papers, repos, or datasets.
2. **No automatic downloading** — users must prepare local PDF/repo/dataset paths in advance.
3. **No full reproduction guarantee** — ReproAgent does not claim complete replication of all paper tables or benchmarks.
4. **Minimal main experiment only** — current version targets the paper's main experiment, not full-scale reproduction.
5. **Manual command confirmation required** — every command is shown in the UI and must be explicitly approved before execution.
6. **Rule-based fallback** — without LLM API keys, many stages use deterministic heuristics rather than deep semantic reasoning.
7. **Safe command whitelist** — only limited command types are allowed (`python`, `pip`, `conda inspect`, `pytest`, `bash *.sh`).

---

## Future Roadmap

- [ ] Unified LLM provider adapter (`OPENAI` / `ANTHROPIC`) wired into all agents
- [ ] Better metric extraction from repo-specific result formats
- [ ] Multi-run experiment tracking and comparison against paper tables
- [ ] Reproducibility score and checklist export for lab notebooks
- [ ] Optional Docker environment suggestion from repo dependencies
- [ ] Batch smoke-test execution with per-run diff reports

---

## License

TBD.
