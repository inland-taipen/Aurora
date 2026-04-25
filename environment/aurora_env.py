"""
Colab-friendly single file — copy to `/content/aurora_env.py` and `from aurora_env import ...`
Collapse logic: “stuck in crisis” only applies after at least one rule change.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class Action(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"


@dataclass
class Observation:
    step: int
    rule_active: str
    resources_total: int
    system_stable: bool
    collapse_risk: float
    workers_alive: int
    belief_mismatch: int


class AuroraEnvironment:
    """
    Minimal but complete environment for SFT on Colab (NORMAL vs CRISIS).
    """

    def __init__(self, grid_size: int = 4) -> None:
        _ = grid_size
        self.rules = {
            "NORMAL": {"move_cost": 1, "respawn_rate": 2, "harvest_yield": 1.0},
            "CRISIS": {"move_cost": 3, "respawn_rate": 4, "harvest_yield": 0.5},
        }
        self.current_rule = "NORMAL"
        self.total_resources = 20
        self.max_resources = 30.0
        self.worker_energy = [100, 100, 100]
        self.worker_resources = [0.0, 0.0, 0.0]
        self.worker_beliefs: List[str] = ["NORMAL", "NORMAL", "NORMAL"]
        self.misinformation_triggered = False
        self.step_count = 0
        self.collapsed = False
        self.collapse_step: Optional[int] = None
        self.rule_just_changed = False
        self.last_rule_change_step = 0
        self._had_rule_change = False
        self.reward_history: List[float] = []
        self.collapse_count = 0

    def reset(self) -> Observation:
        self.total_resources = 20
        self.current_rule = "NORMAL"
        self.worker_energy = [100, 100, 100]
        self.worker_resources = [0.0, 0.0, 0.0]
        self.worker_beliefs = ["NORMAL", "NORMAL", "NORMAL"]
        self.step_count = 0
        self.collapsed = False
        self.collapse_step = None
        self.rule_just_changed = False
        self.misinformation_triggered = False
        self.last_rule_change_step = 0
        self._had_rule_change = False
        return self._get_observation()

    def _get_observation(self) -> Observation:
        mismatch = sum(1 for b in self.worker_beliefs if b != self.current_rule)
        risk = 0.0
        if self.total_resources < 5:
            risk += 0.5
        if min(self.worker_energy) < 20:
            risk += 0.3
        if mismatch > 1:
            risk += 0.2
        return Observation(
            step=self.step_count,
            rule_active=self.current_rule,
            resources_total=int(self.total_resources),
            system_stable=not self.collapsed,
            collapse_risk=min(1.0, risk),
            workers_alive=sum(1 for e in self.worker_energy if e > 0),
            belief_mismatch=mismatch,
        )

    def step(self, aurora_action: str) -> Tuple[Observation, float, bool, dict]:
        self.step_count += 1
        self.rule_just_changed = False

        if aurora_action == Action.ACCEPT or aurora_action == "ACCEPT":
            old = self.current_rule
            self.current_rule = "CRISIS" if old == "NORMAL" else "NORMAL"
            self.rule_just_changed = old != self.current_rule
            self.last_rule_change_step = self.step_count
            self._had_rule_change = True

        if self.step_count % 3 == 0 and not self.collapsed:
            target = random.randint(0, 2)
            self.worker_beliefs[target] = (
                "CRISIS" if self.current_rule == "NORMAL" else "NORMAL"
            )
            self.misinformation_triggered = True

        for i in range(3):
            if self.worker_energy[i] <= 0:
                continue
            belief_bonus = 1.0 if self.worker_beliefs[i] == self.current_rule else 0.5
            rule = self.rules[self.current_rule]
            harvest = float(rule["harvest_yield"]) * belief_bonus * random.uniform(0.8, 1.2)
            collected = min(self.total_resources, harvest)
            self.total_resources -= collected
            self.worker_resources[i] += collected
            energy_cost = float(rule["move_cost"]) * belief_bonus
            self.worker_energy[i] -= energy_cost
            respawn = float(rule["respawn_rate"]) * random.uniform(0.5, 1.5)
            self.total_resources = min(self.max_resources, self.total_resources + respawn)

        stuck_in_crisis = (
            self._had_rule_change
            and self.current_rule == "CRISIS"
            and (self.step_count - self.last_rule_change_step) > 30
        )
        collapse_conditions = [
            self.total_resources < 2.0,
            sum(self.worker_energy) < 30,
            stuck_in_crisis,
        ]
        if any(collapse_conditions) and not self.collapsed:
            self.collapsed = True
            self.collapse_step = self.step_count
            self.collapse_count += 1

        reward = self._calculate_reward()
        self.reward_history.append(reward)
        done = self.collapsed or self.step_count >= 40
        o = self._get_observation()
        info: Dict = {
            "collapsed": self.collapsed,
            "total_resources": self.total_resources,
            "rule": self.current_rule,
            "step": self.step_count,
            "belief_mismatch": o.belief_mismatch,
        }
        return o, reward, done, info

    def _calculate_reward(self) -> float:
        if self.collapsed:
            return -10.0
        resource_reward = sum(self.worker_resources) * 0.5
        alive = sum(1 for e in self.worker_energy if e > 0)
        survival = alive * 0.5
        mismatch = sum(1 for b in self.worker_beliefs if b != self.current_rule)
        mismatch_penalty = float(mismatch) * 1.0
        stability = 0.5 if self.current_rule == "NORMAL" else 0.0
        r = resource_reward + survival + stability - mismatch_penalty
        return max(-5.0, min(10.0, r))
