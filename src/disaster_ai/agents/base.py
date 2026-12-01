"""Base contract for specialized disaster assessment and planning agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from disaster_ai.models import AgentMessage


class BaseAgent(ABC):
    """Abstract base class for all agents coordinated by MissionOrchestrator."""

    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def run(self, context: dict[str, Any]) -> AgentMessage:
        """Execute agent reasoning over structured mission context."""
