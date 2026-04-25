"""Local client for running episodes against `AuroraEnvironment` (no HTTP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from aurora_env.models import AuroraAction, GridWorldAction, GridWorldObservation
from aurora_env.server.aurora_environment import AuroraEnvironment


@dataclass
class EpisodeResult:
    observations: List[GridWorldObservation]
    rewards: List[float]
    total_reward: float
    terminated: bool
    info: Dict[str, Any]


def run_aurora_episode(
    env: AuroraEnvironment,
    policy_fn,
    max_steps: Optional[int] = None,
) -> EpisodeResult:
    """
    `policy_fn(obs: GridWorldObservation) -> AuroraAction` or str 'ACCEPT'/'REJECT'.
    """
    obs = env.reset()
    rews: List[float] = []
    obses: List[GridWorldObservation] = [obs]
    limit = max_steps or env.max_steps
    info: Dict[str, Any] = {}
    done = False

    for _ in range(limit):
        act = policy_fn(obs)
        if isinstance(act, str):
            aa = AuroraAction.ACCEPT_CHANGE if act.upper() == "ACCEPT" else AuroraAction.REJECT_CHANGE
        else:
            aa = act
        obs, r, done, _, info = env.step(GridWorldAction(aurora_action=aa))
        rews.append(r)
        obses.append(obs)
        if done:
            break

    return EpisodeResult(
        observations=obses,
        rewards=rews,
        total_reward=sum(rews),
        terminated=bool(done),
        info=info,
    )


def format_observation_for_llm(obs: GridWorldObservation) -> str:
    """Prompt-friendly block (matches training script)."""
    lines = [
        f"Current step: {obs.step}",
        f"Rule active: {obs.rule_active}",
        f"System stable: {obs.system_stable}",
        f"Collapse imminent: {obs.collapse_imminent}",
    ]
    if obs.total_system_resources is not None:
        lines.append(f"Total system resources: {obs.total_system_resources:.1f}")
    if obs.workers_alive is not None:
        lines.append(f"Workers alive: {obs.workers_alive}")
    if obs.belief_mismatch_count is not None:
        lines.append(f"Belief mismatch count: {obs.belief_mismatch_count}")
    return "\n".join(lines)
