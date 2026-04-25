"""Run from repo root: python scripts/verify_all.py — all non-GPU checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))


def check_grid_env() -> None:
    from aurora_env.models import AuroraAction, GridWorldAction
    from aurora_env.server.aurora_environment import AuroraEnvironment

    env = AuroraEnvironment(grid_size=5, max_steps=40, seed=0)
    obs = env.reset()
    tot = 0.0
    for _ in range(100):
        o, r, done, _, _ = env.step(
            GridWorldAction(
                agent_id="aurora",
                aurora_action=AuroraAction.REJECT_CHANGE,
            )
        )
        tot += r
        if done:
            break
    assert obs.system_stable
    print("grid env OK, sample trajectory reward:", round(tot, 2))


def check_colab_env() -> None:
    import importlib.util

    path = _ROOT / "environment" / "aurora_env.py"
    spec = importlib.util.spec_from_file_location("aurora_colab_env", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["aurora_colab_env"] = mod
    spec.loader.exec_module(mod)
    AuroraEnvironment = mod.AuroraEnvironment
    Action = mod.Action

    env = AuroraEnvironment()
    o = env.reset()
    s = 0.0
    for i in range(50):
        a = Action.REJECT.value
        o, r, done, _ = env.step(a)
        s += r
        if done:
            break
    assert o.step == i + 1
    print("colab aurora_env.py OK, partial reward sum:", round(s, 2))


def check_rewards() -> None:
    from training.rewards import AuroraReward

    r = AuroraReward()
    v = r.compute(
        {
            "resources": 20.0,
            "beliefs": ["NORMAL", "HIGH_COST", "NORMAL"],
            "actual_rule": "NORMAL",
            "collapsed": False,
            "step": 5,
            "rule_just_changed": False,
        }
    )
    assert isinstance(v, float)
    print("AuroraReward OK:", v)


def check_metrics_files() -> None:
    tlog = _ROOT / "results" / "training_log.jsonl"
    if tlog.exists():
        lines = tlog.read_text().strip().splitlines()
        print("training_log.jsonl lines:", len(lines))
    for name in ("training_curve.png", "comparison.png"):
        p = _ROOT / "results" / name
        print(name, "exists" if p.exists() else "MISSING", p.stat().st_size if p.exists() else "")


if __name__ == "__main__":
    check_grid_env()
    check_colab_env()
    check_rewards()
    check_metrics_files()
    print("ALL_CHECKS_OK")
