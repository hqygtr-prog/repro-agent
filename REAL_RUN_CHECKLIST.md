# ReproAgent 真实运行前检查清单

> 生成时间：2026-05-20  
> 目的：在真实本地复现前，确认占位符、路径、LLM、Runtime 闭环是否就绪。

---

## 一、扫描结论摘要

| 类别 | 数量 | 说明 |
|------|------|------|
| 必须立即修复 | 4 | 已在本次检查中修复 |
| 可保留为示例 | 若干 | UI placeholder、文档示例路径、`.env.example` |
| 不影响运行 | 若干 | rule-based 回退、训练骨架脚本、repo 内第三方代码 |

---

## 二、必须立即修复（已修复）

| 问题 | 位置 | 影响 | 修复状态 |
|------|------|------|----------|
| **缺少 `config/llm_client.py`** | 全项目 | 配置了 `.env` 也无法真实调用 LLM | ✅ 已新增 OpenAI-compatible + Anthropic 客户端 |
| **App 未注入 `llm_client`** | `app.py` | 所有 Agent 始终走 rule-based | ✅ 已通过 `build_agent_kwargs()` 注入 |
| **`.env` 加载路径不明确** | `config/settings.py` | 可能读不到项目根目录 `.env` | ✅ 改为 `load_dotenv(PROJECT_ROOT / ".env")` |
| **硬编码默认 repo 路径** | `app.py` Execute Command 区 | 未填路径时误用本地示例 repo | ✅ 改为空字符串，强制用户填写 |
| **生成脚本命令依赖尚未创建的 venv 绝对路径** | `tools/script_builder.py` | Generate Scripts 在 Setup Environment 之前会生成无效命令 | ✅ 改为 workspace 相对路径 + Runtime 注入 venv python |

---

## 三、可保留作为示例（无需改代码）

| 内容 | 位置 | 说明 |
|------|------|------|
| `sk-your-openai-key` 等 | `.env.example` / `README.md` | 公开模板，不应含真实密钥 |
| `placeholder="例如: ./repo/official_repo"` | `app.py` Streamlit 输入框 | UI 提示文本，不是默认值 |
| `/path/to/paper.pdf` | `examples/README.md` | 文档 walkthrough |
| `github.com/your-username/ReproAgent` | `README.md` | 克隆地址占位 |
| `train_generated.py` 中 `placeholder_loss` / `skeleton_run` | `tools/script_builder.py` 生成内容 | **Case B** 故意生成的最小训练骨架，需人工确认后扩展 |
| `repo_diagnosis_report.md` | Case D 生成 | 无法识别模块时的诊断报告，非训练脚本 |

---

## 四、不影响运行（设计如此）

| 内容 | 位置 | 说明 |
|------|------|------|
| `llm_client is None` → rule-based | 各 Agent | 无 API key 时仍可完成扫描/计划/Runtime |
| `verify_basic_imports` 中 torch/sklearn 失败 | `tools/env_builder.py` | 仅记录警告，不阻断安装 |
| `psutil` 缺失 | `tools/system_profiler.py` | CPU/内存信息部分为空，不阻断 profile |
| Planning 页 **Execute Command** 仍要求手动勾选确认 | `app.py` | 旧版安全执行区，与 Workspace Runtime 独立 |
| 用户本地 `repo/`、`datasets/` 内容 | 本地资源 | 已被 `.gitignore` 保护，不会上传到 GitHub |

---

## 五、Runtime 闭环验证

| 检查项 | 实现位置 | 状态 |
|--------|----------|------|
| `.env` 正确读取 | `config/settings.py` → `load_dotenv(PROJECT_ROOT / ".env")` | ✅ |
| LLM API 真实调用 | `config/llm_client.py` → `urllib` HTTP 调用 | ✅（需用户配置 key） |
| repo 复制到 `workspace/repo` | `tools/workspace_manager.py` → `copy_repo_to_workspace()` | ✅ |
| venv 创建在 `workspace/venv` | `tools/env_builder.py` → `create_venv()` | ✅ |
| pip 使用 workspace venv | `tools/env_builder.py` → `get_pip_executable()` | ✅ |
| 生成可执行脚本（非空文件） | `tools/script_builder.py` | ✅（Case A/B/C/D 均写真实 Python/Markdown） |
| 命令使用 workspace venv python | `agents/runtime_agent.py` → `_prepare_command()` | ✅ |
| 日志写入 `workspace/logs` | `tools/command_runner.py` / `install.log` | ✅ |
| 结果写入 `workspace/outputs` | `runtime_summary.json` / `system_profile.json` 等 | ✅ |
| 不修改原始 repo | `workspace_manager` 仅 copy，ScriptBuilder 写 `generated_scripts/` | ✅ |

---

## 六、用户运行前必须准备

### 1. Python 环境

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 环境变量（LLM，可选但推荐）

```bash
cp .env.example .env
```

在 `.env` 中至少配置：

```bash
LLM_PROVIDER=openai          # 或 anthropic / deepseek / openrouter / local / custom
MODEL_NAME=your-model-name
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...         # 或使用 OPENAI_API_KEY 等 provider 专用变量
```

**本地模型示例：**

```bash
LLM_PROVIDER=local
MODEL_NAME=Qwen3-32B
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=EMPTY
```

**第三方中转示例：**

```bash
LLM_PROVIDER=custom
MODEL_NAME=relay-model-name
LLM_BASE_URL=https://your-relay-domain.com/v1
LLM_API_KEY=your-relay-key
```

### 3. 本地路径（必填，由用户提供）

| 用途 | 示例 | 说明 |
|------|------|------|
| 论文 PDF | `./paper/your_paper.pdf` | Planning → Parse Paper |
| 官方 Repo | `./repo/official_repo` | Planning → Scan Repo；Runtime → local_repo_path |
| 数据集目录 | `./datasets` | Planning → Scan Dataset；Runtime → local_dataset_path |

### 4. 前序 JSON 产物（Runtime 推荐）

| 文件 | 默认路径 |
|------|----------|
| `repo_analysis.json` | `outputs/repo_summary/repo_analysis.json` |
| `dataset_summary.json` | `outputs/experiment_plans/dataset_summary.json` |
| `experiment_plan.json` | `outputs/experiment_plans/experiment_plan.json` |

---

## 七、推荐真实运行流程

### Planning Workflow（生成计划）

1. `streamlit run app.py`
2. 确认顶部显示 **LLM 已就绪**（或接受 rule-based 回退）
3. **Parse Paper** → 填写本地 PDF 路径
4. **Scan Repo** → 填写本地 repo 路径
5. **Check Consistency**
6. **Scan Dataset** → 填写本地 dataset 路径
7. **Generate Experiment Plan**

### Workspace Runtime（真实执行）

1. 切换到 **Workspace Runtime** Tab
2. **Create Workspace**（project_name + repo + dataset）
3. **Setup Environment**（创建 `workspace/venv` 并 pip install）
4. **Profile System**
5. **Generate Scripts**（需 `repo_analysis_path`）
6. **Run Smoke Test**
7. **Run Main Experiments**

> **顺序建议：** Setup Environment → Generate Scripts → Smoke Test → Main Experiments  
> 这样 `_prepare_command()` 才能将 `python` 替换为已存在的 `workspace/venv` Python。

---

## 八、运行后应检查的产物

```
workspaces/<project>_<timestamp>/
├── repo/                          # 复制的官方 repo
├── venv/                          # 隔离 Python 环境
├── logs/
│   ├── install.log
│   ├── command_run_*.log
│   └── log_diagnosis.json
├── outputs/
│   ├── system_profile.json
│   ├── environment_status.json
│   ├── smoke_test_status.json
│   ├── main_experiment_status.json
│   └── runtime_summary.json
├── generated_scripts/
│   ├── script_manifest.json
│   ├── run_official_*_wrapper.py  # Case A
│   └── smoke_test_generated.py    # Case B
└── metadata/
    └── workspace_metadata.json
```

---

## 九、已知限制（真实运行时需知晓）

1. **Case B `train_generated.py`** 是最小训练骨架，不会自动复现复杂论文训练逻辑；指标为 placeholder，需人工审查。
2. **Case D** 只生成诊断报告，不会生成可训练脚本。
3. **部分官方 repo 的 requirements** 可能含 torch 等大包，首次 pip install 耗时较长且需网络。
4. **无 LLM key** 时仍可运行，但论文解析/一致性/实验计划质量下降。
5. **Planning 页 Execute Command** 直接在原 repo 目录执行，与 Workspace Runtime 隔离机制不同。

---

## 十、快速自检命令

```bash
# 1. 检查依赖
pip install -r requirements.txt

# 2. 检查 .env 是否被读取（不打印真实 key）
python -c "from config.llm_client import describe_llm_status; import json; print(json.dumps(describe_llm_status(), indent=2))"

# 3. 检查 workspace 模块
python -c "from tools.workspace_manager import WorkspaceManager; from tools.script_builder import ScriptBuilder; print('ok')"
```

---

## 十一、GitHub 安全提醒

以下路径已在 `.gitignore` 中，**请勿提交**：

- `.env`
- `repro_env/` / `.venv/` / `venv/`
- `outputs/` / `logs/` / `workspaces/`
- `datasets/` / `data/`
- `*.ckpt` / `*.pth` / `*.pt` / 模型权重

仅提交 `.env.example`（无真实密钥）。
