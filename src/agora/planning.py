"""Planner adapters and dependency validation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

from .types import TaskUnit


class StaticPlanner:
    """Return caller-supplied units, useful for benchmark-provided decompositions."""

    def __init__(self, units: Sequence[TaskUnit]) -> None:
        self._units = tuple(units)

    def plan(self, task: str) -> tuple[TaskUnit, ...]:
        del task
        return self._units


class CallablePlanner:
    """Adapt any planning function without coupling Agora to an LLM SDK."""

    def __init__(self, function: Callable[[str], Sequence[TaskUnit]]) -> None:
        self._function = function

    def plan(self, task: str) -> tuple[TaskUnit, ...]:
        return tuple(self._function(task))


def topological_order(units: Sequence[TaskUnit]) -> tuple[TaskUnit, ...]:
    """Validate a task-unit graph and return a deterministic execution order."""

    by_id: dict[str, TaskUnit] = {}
    for unit in units:
        if unit.unit_id in by_id:
            raise ValueError(f"duplicate task-unit id: {unit.unit_id}")
        by_id[unit.unit_id] = unit

    dependents: dict[str, list[str]] = defaultdict(list)
    indegree = {unit_id: 0 for unit_id in by_id}
    for unit in units:
        for dependency in unit.dependencies:
            if dependency not in by_id:
                raise ValueError(
                    f"task unit {unit.unit_id!r} depends on unknown unit {dependency!r}"
                )
            dependents[dependency].append(unit.unit_id)
            indegree[unit.unit_id] += 1

    ready = sorted(unit_id for unit_id, degree in indegree.items() if degree == 0)
    ordered: list[TaskUnit] = []
    while ready:
        unit_id = ready.pop(0)
        ordered.append(by_id[unit_id])
        for dependent in sorted(dependents[unit_id]):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
        ready.sort()

    if len(ordered) != len(by_id):
        raise ValueError("task-unit dependencies contain a cycle")
    return tuple(ordered)

