"""
AURORA's reward system — multi-objective shaping (tunable weights).
Can mirror env dense reward; use for alternate training or logging.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class AuroraReward:
    """
    R = α·stability + β·alignment + γ·recovery - δ·collapse
    """

    def __init__(self) -> None:
        self.stability_weight = 0.4
        self.alignment_weight = 0.3
        self.recovery_weight = 0.2
        self.collapse_penalty = 10.0
        self.recovery_start_step: Optional[int] = None
        self.last_collapse_step: Optional[int] = None

    def compute(self, env_state: Dict[str, Any]) -> float:
        reward = 0.0
        res = float(env_state.get("resources", 0))
        resource_score = res * 0.1
        reward += self.stability_weight * resource_score

        beliefs = env_state.get("beliefs", [])
        actual = env_state.get("actual_rule", "NORMAL")
        mismatches = sum(1 for b in beliefs if b != actual)
        alignment_score = -mismatches * 0.5
        reward += self.alignment_weight * alignment_score

        if env_state.get("rule_just_changed", False):
            self.recovery_start_step = int(env_state.get("step", 0))
        if self.recovery_start_step is not None and not env_state.get("rule_just_changed", False):
            st = int(env_state.get("step", 0))
            recovery_time = st - self.recovery_start_step
            recovery_score = max(0.0, 1.0 - recovery_time / 20.0)
            reward += self.recovery_weight * recovery_score
            if recovery_time > 5:
                self.recovery_start_step = None

        if env_state.get("collapsed", False):
            reward -= self.collapse_penalty
            self.last_collapse_step = int(env_state.get("step", 0))

        return reward
