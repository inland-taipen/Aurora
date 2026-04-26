# Project AURORA

A **meta-agent** (AURORA) learns **ACCEPT** vs **REJECT** for proposed reality/rule changes in a simulated environment where **workers**, **influence/misinformation**, and **unstable rules** interact.

This repo matches the **OpenEnv-style layout** + **Colab single-file env** from the AURORA implementation guide.

## Links (for submissions)

| | URL |
|---|-----|
| **Trained model (HF Hub)** | [lokiii005/Aurora](https://huggingface.co/lokiii005/Aurora) |
| **Live demo (Gradio Space)** | **Deploy from [`space/`](space/)** — `app.py` + `requirements.txt`, variable `AURORA_MODEL=lokiii005/Aurora`. See [`space/README.md`](space/README.md). |
| **Model card (paste into HF README)** | [`docs/hf_readme_paste.md`](docs/hf_readme_paste.md) — instructions: [`docs/MODEL_CARD_HF.md`](docs/MODEL_CARD_HF.md) |

## Colab and Hugging Face (detailed)

- **Colab cells in execution order (quickest copy-paste):** [`docs/COLAB_CELLS_IN_ORDER.md`](docs/COLAB_CELLS_IN_ORDER.md)  
- **All Colab cells (longer guide):** [`docs/COLAB_COMPLETE_GUIDE.md`](docs/COLAB_COMPLETE_GUIDE.md)  
- **Uploadable notebook:** [`colab/AURORA_TRAIN_COLAB.ipynb`](colab/AURORA_TRAIN_COLAB.ipynb) (in Colab: **File → Upload notebook**)  
- **HF + Space + Git extra notes:** [`docs/COLAB_AND_HF.md`](docs/COLAB_AND_HF.md)

## All local phases (script)

From the repo root (creates `.venv` if needed):

```bash
bash scripts/run_all.sh
```

This runs: import check → 30-episode `train_aurora --collect-only` → `training_log.jsonl` + `training_curve.png` + `comparison.png` → `verify_all` → `eval_baseline` → Gradio UI build. **Phase 3 full SFT** (Unsloth) is for **Colab/CUDA** only; run `python -m training.train_aurora` there after `pip install -e ".[training]"` and Unsloth.

## Quick check

```bash
cd aurora
python3 -m venv venv
source venv/bin/activate
pip install -e .
python -c "from aurora_env.server.aurora_environment import AuroraEnvironment; e=AuroraEnvironment(); print(e.reset().model_dump())"
```

## Layout

| Path | Role |
|------|------|
| `aurora_env/models.py` | `GridWorldAction`, `GridWorldObservation`, enums |
| `aurora_env/server/aurora_environment.py` | Grid sim: AURORA + autonomous worker simulation each step |
| `aurora_env/client.py` | `format_observation_for_llm`, `run_aurora_episode` |
| `training/rewards.py` | Multi-objective `AuroraReward` (optional) |
| `training/train_aurora.py` | Data collection; full Unsloth SFT when GPU deps installed |
| `training/metrics.py` | `training_log.jsonl` → plots |
| `environment/aurora_env.py` | **Colab** copy-paste: NORMAL/CRISIS, no OpenEnv |
| `demo/app.py` | **Gradio** Space stub (`AURORA_MODEL` env) |
| `colab_notebooks/` | Minimal Colab entry notebooks |

## Commands

- **Generate SFT data (CPU OK):**  
  `python -m training.train_aurora --collect-only --out results`
- **Plots:** create `results/training_log.jsonl` (JSON lines: `{"step", "reward"}`) then  
  `python -c "from training.metrics import plot_training_curve; plot_training_curve('results/training_log.jsonl', 'results/training_curve.png')"`

## Training on Colab / GPU

Install Unsloth + TRL (see [Unsloth](https://github.com/unslothai/unsloth)), add `training` optional deps:

```bash
pip install -e ".[training]"
```

Copy `environment/aurora_env.py` to Colab as `aurora_env.py` **or** install this package path on Colab, then use the `train_aurora` cells from your guide (Gemma-2B-it + LoRA).

## One-liner (pitch)

*We did not train agents to act better. We trained an AI to decide what kind of reality allows intelligence to exist.*

## Python version

**3.9+** (3.10+ recommended for type-checkers).
