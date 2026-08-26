"""Protocols for connecting planners, agents, calibrators, and verifiers."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from .types import Context, CostProfile, TaskUnit, UnitResult


class Planner(Protocol):
    def plan(self, task: str) -> Sequence[TaskUnit]:
        """Return task units and their dependency edges."""


class Agent(Protocol):
    agent_id: str
    capabilities: frozenset[str]
    cost: CostProfile

    def confidence(self, unit: TaskUnit, context: Context) -> float:
        """Return a self-reported success probability in [0, 1].

        Context contains the original request under ``TASK_CONTEXT_KEY`` and
        dependency outputs under their task-unit ids.
        """

    def execute(self, unit: TaskUnit, context: Context) -> str:
        """Execute one task unit."""


class ConfidenceCalibrator(Protocol):
    def calibrate(
        self, agent_id: str, unit: TaskUnit, raw_confidence: float
    ) -> float:
        """Map raw confidence to an estimated probability of success."""


@runtime_checkable
class UpdatableCalibrator(ConfidenceCalibrator, Protocol):
    def update(
        self,
        agent_id: str,
        unit: TaskUnit,
        raw_confidence: float,
        correct: bool,
    ) -> None:
        """Update online calibration when reliable feedback exists."""


class Verifier(Protocol):
    def verify(self, unit: TaskUnit, output: str, context: Context) -> bool | None:
        """Return correctness when it can be verified, otherwise None."""


class Composer(Protocol):
    def compose(self, task: str, results: Sequence[UnitResult]) -> str:
        """Compose unit outputs into a final answer."""
