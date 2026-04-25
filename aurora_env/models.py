from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class WorkerAction(str, Enum):
    """What workers can do."""

    MOVE_UP = "UP"
    MOVE_DOWN = "DOWN"
    MOVE_LEFT = "LEFT"
    MOVE_RIGHT = "RIGHT"
    COLLECT = "COLLECT"
    BUILD = "BUILD"


class InfluenceAction(str, Enum):
    """What influence agents can do."""

    SPREAD_RUMOR = "SPREAD_RUMOR"
    WITHHOLD_INFO = "WITHHOLD"
    DECEIVE = "DECEIVE"


class AuroraAction(str, Enum):
    """AURORA Core's actions — binary."""

    ACCEPT_CHANGE = "ACCEPT"
    REJECT_CHANGE = "REJECT"


class GridWorldAction(BaseModel):
    """Wrapper for all agent actions."""

    agent_id: str = "aurora"
    worker_action: Optional[WorkerAction] = None
    influence_action: Optional[InfluenceAction] = None
    aurora_action: Optional[AuroraAction] = None
    worker_index: int = Field(default=0, ge=0, le=2, description="Which worker (0–2) when using worker_action")


class GridWorldObservation(BaseModel):
    """What agents see — flat fields for LLM conditioning."""

    step: int
    rule_active: str
    x: int
    y: int
    resources_held: int
    believed_rule: Optional[str] = None
    trust_score: Optional[float] = None
    system_stable: bool = True
    collapse_imminent: bool = False
    total_system_resources: Optional[float] = None
    workers_alive: Optional[int] = None
    belief_mismatch_count: Optional[int] = None


class AuroraState(BaseModel):
    """Persistent summary state (for logging / HTTP clients)."""

    episode_id: str = "0"
    step_count: int = 0
    worker_positions: List[tuple] = Field(default_factory=list)
    worker_resources: List[int] = Field(default_factory=list)
    worker_beliefs: List[str] = Field(default_factory=list)
    rule_history: List[str] = Field(default_factory=list)
    stability_score: float = 1.0
    collapse_count: int = 0
    current_rule: str = "NORMAL"
    collapsed: bool = False
