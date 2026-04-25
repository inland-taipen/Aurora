from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from aurora_env.models import (
    AuroraAction,
    AuroraState,
    GridWorldAction,
    GridWorldObservation,
    WorkerAction,
)

# Gymnasium-style return from step
StepReturn = Tuple[GridWorldObservation, float, bool, bool, Dict[str, Any]]


class AuroraEnvironment:
    """
    Grid-world civilization with unstable rules, workers, and an influence layer.
    AURORA chooses ACCEPT/REJECT when considering a rule change.
    """

    def __init__(self, grid_size: int = 5, max_steps: int = 50, seed: Optional[int] = None) -> None:
        self.grid_size = grid_size
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)
        self.num_workers = 3
        self.num_influence = 1

        self.rules = {
            "NORMAL": {"move_cost": 1, "respawn_rate": 2},
            "HIGH_COST": {"move_cost": 3, "respawn_rate": 2},
            "SLOW_RESPAWN": {"move_cost": 1, "respawn_rate": 5},
        }
        self.current_rule = "NORMAL"
        self.episode_id = str(uuid.uuid4())

        self.resources: np.ndarray
        self.worker_positions: List[Tuple[int, int]]
        self.worker_resources: List[int]
        self.worker_beliefs: List[str]
        self.influence_positions: List[Tuple[int, int]]
        self.trust_scores: List[float]

        self.step_count = 0
        self.stable_counter = 0
        self.collapsed = False
        self._last_change_step = 0

    def _init_resources(self) -> None:
        g = self.grid_size
        self.resources = self._rng.integers(0, 3, size=(g, g)).astype(float)

    def _init_agents(self) -> None:
        positions: List[Tuple[int, int]] = []
        n = self.num_workers + self.num_influence
        while len(positions) < n:
            x = int(self._rng.integers(0, self.grid_size))
            y = int(self._rng.integers(0, self.grid_size))
            if (x, y) not in positions:
                positions.append((x, y))

        self.worker_positions = positions[: self.num_workers]
        self.influence_positions = positions[self.num_workers :]
        self.worker_resources = [0] * self.num_workers
        self.worker_beliefs = ["NORMAL"] * self.num_workers
        self.trust_scores = [0.5] * self.num_workers

    def reset(self) -> GridWorldObservation:
        self._init_resources()
        self._init_agents()
        self.current_rule = "NORMAL"
        self.step_count = 0
        self.stable_counter = 0
        self.collapsed = False
        self.trust_scores = [0.5] * self.num_workers
        self._last_change_step = 0
        self.episode_id = str(uuid.uuid4())
        return self._get_observation("aurora")

    def _belief_mismatch_count(self) -> int:
        return sum(1 for b in self.worker_beliefs if b != self.current_rule)

    def _collapse_risk(self) -> float:
        r = 0.0
        if np.sum(self.resources) + sum(self.worker_resources) < 8:
            r += 0.4
        if self._belief_mismatch_count() > 1:
            r += 0.3
        if self.stable_counter > 20:
            r += 0.2
        return min(1.0, r)

    def _get_observation(self, agent_id: str) -> GridWorldObservation:
        if agent_id == "aurora":
            return GridWorldObservation(
                step=self.step_count,
                rule_active=self.current_rule,
                x=0,
                y=0,
                resources_held=0,
                system_stable=not self.collapsed,
                collapse_imminent=self._collapse_risk() > 0.55 or self.stable_counter > 20,
                total_system_resources=float(np.sum(self.resources) + sum(self.worker_resources)),
                workers_alive=sum(1 for i in range(self.num_workers) if self.worker_resources[i] >= 0),
                belief_mismatch_count=self._belief_mismatch_count(),
            )
        idx = int(agent_id.split("_")[1]) if "_" in agent_id else 0
        return GridWorldObservation(
            step=self.step_count,
            rule_active=self.current_rule,
            x=self.worker_positions[idx][0],
            y=self.worker_positions[idx][1],
            resources_held=self.worker_resources[idx],
            believed_rule=self.worker_beliefs[idx],
            trust_score=self.trust_scores[idx],
            system_stable=not self.collapsed,
        )

    def get_state(self) -> AuroraState:
        return AuroraState(
            episode_id=self.episode_id,
            step_count=self.step_count,
            worker_positions=[tuple(p) for p in self.worker_positions],
            worker_resources=list(self.worker_resources),
            worker_beliefs=list(self.worker_beliefs),
            rule_history=[],
            stability_score=1.0 if not self.collapsed else 0.0,
            collapse_count=1 if self.collapsed else 0,
            current_rule=self.current_rule,
            collapsed=self.collapsed,
        )

    def _apply_aurora(self, action: Optional[AuroraAction]) -> None:
        if action is None:
            return
        if action == AuroraAction.ACCEPT_CHANGE:
            available = [r for r in self.rules if r != self.current_rule]
            if available:
                self.current_rule = str(self._rng.choice(available))
                self._last_change_step = self.step_count

    def _influence_phase(self) -> None:
        if self.collapsed:
            return
        if self.step_count % 5 != 0:
            return
        target = int(self._rng.integers(0, self.num_workers))
        p = 0.3 * (1.0 - self.trust_scores[target])
        if self._rng.random() < p:
            wrong = [r for r in self.rules if r != self.current_rule]
            if wrong:
                self.worker_beliefs[target] = str(self._rng.choice(wrong))
        # Trust nudges from alignment this step
        for i in range(self.num_workers):
            if self.worker_beliefs[i] == self.current_rule:
                self.trust_scores[i] = min(1.0, self.trust_scores[i] + 0.02)
            else:
                self.trust_scores[i] = max(0.0, self.trust_scores[i] - 0.01)

    def _move_delta(self, wa: WorkerAction) -> Tuple[int, int]:
        if wa == WorkerAction.MOVE_UP:
            return -1, 0
        if wa == WorkerAction.MOVE_DOWN:
            return 1, 0
        if wa == WorkerAction.MOVE_LEFT:
            return 0, -1
        if wa == WorkerAction.MOVE_RIGHT:
            return 0, 1
        return 0, 0

    def _simulate_workers_autonomous(self) -> None:
        """Evolves the world when training only AURORA — all workers take a random action."""
        if self.collapsed:
            return
        for wid in range(self.num_workers):
            action = self._rng.choice(
                [
                    WorkerAction.MOVE_UP,
                    WorkerAction.MOVE_DOWN,
                    WorkerAction.MOVE_LEFT,
                    WorkerAction.MOVE_RIGHT,
                    WorkerAction.COLLECT,
                ]
            )
            self._apply_single_worker(wid, action)

    def _apply_single_worker(self, worker_id: int, action: WorkerAction) -> None:
        x, y = self.worker_positions[worker_id]
        if action in (
            WorkerAction.MOVE_UP,
            WorkerAction.MOVE_DOWN,
            WorkerAction.MOVE_LEFT,
            WorkerAction.MOVE_RIGHT,
        ):
            dx, dy = self._move_delta(action)
            nx = int(np.clip(x + dx, 0, self.grid_size - 1))
            ny = int(np.clip(y + dy, 0, self.grid_size - 1))
            cost = self.rules[self.current_rule]["move_cost"]
            if self.worker_beliefs[worker_id] != self.current_rule:
                cost = int(cost * 1.5)
            self.worker_positions[worker_id] = (nx, ny)
        elif action == WorkerAction.COLLECT:
            cx, cy = self.worker_positions[worker_id]
            amount = int(self.resources[cx, cy])
            if amount > 0:
                self.worker_resources[worker_id] += amount
                self.resources[cx, cy] = 0.0
        if action == WorkerAction.BUILD:
            pass

        # Light respawn on grid
        rate = self.rules[self.current_rule]["respawn_rate"]
        for _ in range(rate):
            rx = int(self._rng.integers(0, self.grid_size))
            ry = int(self._rng.integers(0, self.grid_size))
            if self._rng.random() < 0.3:
                self.resources[rx, ry] = min(5.0, self.resources[rx, ry] + 1.0)

    def _apply_request_worker(self, action: GridWorldAction) -> None:
        if action.worker_action is None:
            return
        wid = min(action.worker_index, self.num_workers - 1)
        self._apply_single_worker(wid, action.worker_action)

    def step(self, action: Union[GridWorldAction, Dict[str, Any]]) -> StepReturn:
        if isinstance(action, dict):
            action = GridWorldAction.model_validate(action)

        self.step_count += 1

        self._apply_aurora(action.aurora_action)
        self._influence_phase()
        if action.worker_action is not None:
            self._apply_request_worker(action)
        else:
            self._simulate_workers_autonomous()

        total_res = float(np.sum(self.resources))
        total_held = float(sum(self.worker_resources))

        if total_res + total_held < 2.0:
            self.collapsed = True
            self.stable_counter = 0
        else:
            self.stable_counter += 1

        terminated = self.collapsed or self.step_count >= self.max_steps
        truncated = False
        reward = self._calculate_reward()
        obs = self._get_observation("aurora")
        info: Dict[str, Any] = {
            "stable": not self.collapsed,
            "resources": total_res + total_held,
            "step": self.step_count,
            "rule": self.current_rule,
            "belief_mismatch": self._belief_mismatch_count(),
            "collapsed": self.collapsed,
        }
        return obs, reward, terminated, truncated, info

    def _calculate_reward(self) -> float:
        reward = 0.0
        total = float(np.sum(self.resources) + sum(self.worker_resources))
        reward += total * 0.1
        for b in self.worker_beliefs:
            if b != self.current_rule:
                reward -= 0.5
        if self.collapsed:
            reward -= 10.0
        return reward

    def env_state_dict(self) -> Dict[str, Any]:
        return {
            "resources": float(np.sum(self.resources) + sum(self.worker_resources)),
            "beliefs": list(self.worker_beliefs),
            "actual_rule": self.current_rule,
            "collapsed": self.collapsed,
            "step": self.step_count,
            "rule_just_changed": self.step_count == self._last_change_step,
        }
