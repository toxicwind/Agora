"""Small adapters for connecting model or tool functions to Agora."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from .types import Context, CostProfile, TaskUnit


ConfidenceFunction = Callable[[TaskUnit, Context], float]
ExecutionFunction = Callable[[TaskUnit, Context], str]


class FunctionAgent:
    """Wrap plain Python callables as an Agora agent.

    Provider SDKs remain outside the core package. A caller may place an API,
    local model, or tool invocation inside either callable.
    """

    def __init__(
        self,
        agent_id: str,
        *,
        confidence: ConfidenceFunction,
        execute: ExecutionFunction,
        cost: CostProfile,
        capabilities: Iterable[str] = (),
    ) -> None:
        if not agent_id.strip():
            raise ValueError("agent_id must not be empty")
        self.agent_id = agent_id
        self.cost = cost
        self.capabilities = frozenset(capabilities)
        self._confidence = confidence
        self._execute = execute

    def confidence(self, unit: TaskUnit, context: Context) -> float:
        value = float(self._confidence(unit, context))
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"agent {self.agent_id!r} returned confidence outside [0, 1]"
            )
        return value

    def execute(self, unit: TaskUnit, context: Context) -> str:
        return str(self._execute(unit, context))

