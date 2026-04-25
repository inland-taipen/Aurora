#!/usr/bin/env bash
# All local phases (no GPU SFT). From repo root: bash scripts/run_all.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.mplconfig}"
mkdir -p "$MPLCONFIGDIR"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate
pip install -U pip -q
pip install -e . matplotlib -q
pip install "huggingface-hub==0.19.4" "gradio==4.44.0" -q 2>/dev/null || true

echo "== Phase: import check =="
python -c "from aurora_env.server.aurora_environment import AuroraEnvironment; e=AuroraEnvironment(); o=e.reset(); assert o.system_stable; print('OpenEnv-style grid OK')"

echo "== Phase: 30-episode SFT data collection =="
python -m training.train_aurora --collect-only --episodes 30 --out results

echo "== Phase: training_log + figures =="
python - <<'PY'
import json
from pathlib import Path
raw = json.loads(Path("results/raw_experiences.json").read_text())
n = 50
lines: list = []
for i in range(0, len(raw), n):
    ch = raw[i : i + n]
    if not ch:
        break
    total = sum(x["reward"] for x in ch)
    lines.append(json.dumps({"step": len(lines) + 1, "reward": total}))
Path("results/training_log.jsonl").write_text("\n".join(lines) + "\n")
from training.metrics import plot_training_curve, create_comparison_chart
plot_training_curve("results/training_log.jsonl", "results/training_curve.png")
create_comparison_chart(out_path="results/comparison.png")
print("Wrote results/training_curve.png, results/comparison.png")
PY

echo "== Phase: verify + baselines =="
python scripts/verify_all.py
python scripts/eval_baseline.py

echo "== Phase: Gradio (no model, heuristic only) =="
GRADIO_ANALYTICS_ENABLED=False python -c "import os, sys; os.environ['GRADIO_ANALYTICS_ENABLED']='0'; sys.path.insert(0,'demo'); import app; app.build_demo(); print('Gradio UI OK')"

echo "== OpenEnv core (optional; needs Python 3.10+ for upstream package) =="
python -c "import importlib; importlib.util.find_spec('openenv_core') and __import__('openenv_core'); print('openenv_core import skipped on 3.9')" 2>/dev/null || echo "(skip) openenv_core not installed or incompatible with this Python"

echo "== GPU SFT: run on Colab: python -m training.train_aurora (no --collect-only) =="
echo "DONE run_all.sh"
