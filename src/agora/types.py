"""Typed records shared by the Agora orchestration pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence


TASK_CONTEXT_KEY = "__agora_task__"


def _frozen_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True, slots=True)
class CostProfile:
    """Per-agent execution cost used by the auction.

    Prices are expressed per million tokens. Throughput is output tokens per
    second. The framework does not fetch or assume provider prices.
    """

    input_price: float
    output_price: float
    throughput: float

    def __post_init__(self) -> None:
        if self.input_price < 0 or self.output_price < 0:
            raise ValueError("token prices must be non-negative")
        if self.throughput <= 0:
            raise ValueError("throughput must be positive")


@dataclass(frozen=True, slots=True)
class TaskUnit:
    """An auctionable unit produced by a planner or supplied by a benchmark."""

    unit_id: str
    instruction: str
    dependencies: tuple[str, ...] = ()
    required_capabilities: frozenset[str] = frozenset()
    eligible_agents: frozenset[str] = frozenset()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.unit_id.strip():
            raise ValueError("unit_id must not be empty")
        if self.unit_id == TASK_CONTEXT_KEY:
            raise ValueError(f"unit_id {TASK_CONTEXT_KEY!r} is reserved")
        if not self.instruction.strip():
            raise ValueError("instruction must not be empty")
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(
            self, "required_capabilities", frozenset(self.required_capabilities)
        )
        object.__setattr__(self, "eligible_agents", frozenset(self.eligible_agents))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class Bid:
    """One agent's scored bid for a task unit."""

    agent_id: str
    raw_confidence: float
    calibrated_confidence: float
    normalized_cost: float
    score: float


@dataclass(frozen=True, slots=True)
class UnitResult:
    """Auction and execution record for one task unit."""

    unit: TaskUnit
    winner_id: str
    output: str
    bids: tuple[Bid, ...]
    correctness: bool | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    """Structured output of an Agora run."""

    task: str
    units: tuple[TaskUnit, ...]
    unit_results: tuple[UnitResult, ...]
    final_answer: str

    def result_for(self, unit_id: str) -> UnitResult:
        for result in self.unit_results:
            if result.unit.unit_id == unit_id:
                return result
        raise KeyError(unit_id)


Context = Mapping[str, str]
TaskSequence = Sequence[TaskUnit]
