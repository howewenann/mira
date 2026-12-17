"""Read-only team presentation contracts and address syntax for frontends."""

from agent.teams.messages import ADDRESS, TEAM_COORDINATION_RESPONSES, addressed_prompt
from agent.teams.registry import LEAD
from core.interface.teams import TeammateInspection, TeammateRequest

__all__ = [
    "ADDRESS", "LEAD", "TEAM_COORDINATION_RESPONSES", "TeammateInspection", "TeammateRequest", "addressed_prompt",
]
