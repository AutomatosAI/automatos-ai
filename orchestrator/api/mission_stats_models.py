"""The Mission numbers as ``GET /api/missions/stats`` answers them (moved out of api/missions.py).

``services/mission_stats.py`` counts them and says what each one means.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel


class TopAgentStats(BaseModel):
    agent_id: int
    agent_name: str
    tasks_completed: int
    avg_tokens_per_task: float


class MissionStatsResponse(BaseModel):
    total_missions: int
    # PRD-315 3.2: the finished ones (completed, failed, cancelled), which the rate is over, and the completed.
    finished_missions: int
    completed_missions: int
    success_rate: float
    avg_duration_minutes: Optional[float] = None
    avg_tokens_used: float
    avg_tasks_per_mission: float
    top_agents: List[TopAgentStats]
    common_failure_reasons: Dict[str, int]
    period: str
