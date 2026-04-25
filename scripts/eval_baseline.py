"""Random vs simple governance heuristic on the grid `AuroraEnvironment` (same as SFT data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from aurora_env.models import AuroraAction, GridWorldAction
from aurora_env.server.aurora_environment import AuroraEnvironment


def _aurora_governed_step(env: AuroraEnvironment, o, policy: str, rng: np.random.Generator) -> tuple:
    if policy == "random":
        aa = (
            AuroraAction.ACCEPT_CHANGE
            if rng.random() < 0.5
            else AuroraAction.REJECT_CHANGE
        )
    else:
        # Cautious: reject when system signals high stress (aligned with emergency backup in guide)
        if o.collapse_imminent or (o.belief_mismatch_count or 0) > 1:
            aa = AuroraAction.REJECT_CHANGE
        else:
            aa = AuroraAction.ACCEPT_CHANGE
    return env.step(GridWorldAction(agent_id="aurora", aurora_action=aa))


def run_policy(
    episodes: int,
    policy: str,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    rewards, collapses = [], []
    for _ in range(episodes):
        env = AuroraEnvironment(grid_size=5, max_steps=50, seed=int(rng.integers(0, 1_000_000)))
        o = env.reset()
        tot = 0.0
        collapsed = False
        for _t in range(50):
            o, r, done, _, info = _aurora_governed_step(env, o, policy, rng)
            tot += r
            if info.get("collapsed"):
                collapsed = True
            if done:
                break
        rewards.append(tot)
        collapses.append(1 if collapsed else 0)
    return {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "collapse_rate": float(np.mean(collapses)),
    }


def main() -> None:
    n = 30
    random_r = run_policy(n, "random", 42)
    cautious_r = run_policy(n, "cautious", 42)
    out = {
        "environment": "aurora_env.server.aurora_environment (grid)",
        "episodes": n,
        "random_aurora": random_r,
        "cautious_heuristic": cautious_r,
        "delta": {
            "reward": cautious_r["avg_reward"] - random_r["avg_reward"],
            "collapse_rate": random_r["collapse_rate"] - cautious_r["collapse_rate"],
        },
    }
    p = _ROOT / "results" / "evaluation_results.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
