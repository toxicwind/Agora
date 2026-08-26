"""End-to-end Agora orchestration."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .auction import AuctionConfig, select_winner
from .interfaces import (
    Agent,
    Composer,
    ConfidenceCalibrator,
    Planner,
    UpdatableCalibrator,
    Verifier,
)
from .planning import topological_order
from .types import Bid, Context, RunResult, TASK_CONTEXT_KEY, TaskUnit, UnitResult


class TerminalUnitComposer:
    """Return all terminal outputs; replace for task-specific synthesis."""

    def compose(self, task: str, results: Sequence[UnitResult]) -> str:
        del task
        if not results:
            raise ValueError("cannot compose an empty run")
        dependencies = {
            dependency
            for result in results
            for dependency in result.unit.dependencies
        }
        terminals = [
            result for result in results if result.unit.unit_id not in dependencies
        ]
        if len(terminals) == 1:
            return terminals[0].output
        return "\n\n".join(
            f"[{result.unit.unit_id}]\n{result.output}" for result in terminals
        )


class Agora:
    """Plan, calibrate bids, allocate task units, execute, and optionally refine."""

    def __init__(
        self,
        *,
        planner: Planner,
        agents: Iterable[Agent],
        calibrator: ConfidenceCalibrator,
        auction: AuctionConfig | None = None,
        composer: Composer | None = None,
        verifier: Verifier | None = None,
    ) -> None:
        self._planner = planner
        agent_list = tuple(agents)
        if not agent_list:
            raise ValueError("at least one agent is required")
        agent_ids = [agent.agent_id for agent in agent_list]
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("agent ids must be unique")
        self._agents = {agent.agent_id: agent for agent in agent_list}
        self._calibrator = calibrator
        self._auction = auction or AuctionConfig()
        self._composer = composer or TerminalUnitComposer()
        self._verifier = verifier

    def run(self, task: str) -> RunResult:
        units = topological_order(self._planner.plan(task))
        outputs: dict[str, str] = {}
        results: list[UnitResult] = []

        for unit in units:
            context = self._context_for(task, unit, outputs)
            candidates = self._eligible_agents(unit)
            bids = tuple(self._bid(agent, unit, context) for agent in candidates)
            winner_bid = select_winner(bids)
            winner = self._agents[winner_bid.agent_id]
            output = winner.execute(unit, context)

            correctness = None
            if self._verifier is not None:
                correctness = self._verifier.verify(unit, output, context)
                if correctness is not None and isinstance(
                    self._calibrator, UpdatableCalibrator
                ):
                    self._calibrator.update(
                        winner.agent_id,
                        unit,
                        winner_bid.raw_confidence,
                        correctness,
                    )

            outputs[unit.unit_id] = output
            results.append(
                UnitResult(
                    unit=unit,
                    winner_id=winner.agent_id,
                    output=output,
                    bids=tuple(sorted(bids, key=lambda bid: (-bid.score, bid.agent_id))),
                    correctness=correctness,
                )
            )

        final_answer = self._composer.compose(task, results)
        return RunResult(task, units, tuple(results), final_answer)

    def _bid(self, agent: Agent, unit: TaskUnit, context: Context) -> Bid:
        raw = float(agent.confidence(unit, context))
        if not 0.0 <= raw <= 1.0:
            raise ValueError(
                f"agent {agent.agent_id!r} returned confidence outside [0, 1]"
            )
        calibrated = float(self._calibrator.calibrate(agent.agent_id, unit, raw))
        if not 0.0 <= calibrated <= 1.0:
            raise ValueError("calibrator returned a value outside [0, 1]")
        normalized_cost = self._auction.normalized_cost(agent.cost)
        score = self._auction.score(calibrated, normalized_cost)
        return Bid(agent.agent_id, raw, calibrated, normalized_cost, score)

    def _eligible_agents(self, unit: TaskUnit) -> tuple[Agent, ...]:
        candidates = []
        for agent in self._agents.values():
            if unit.eligible_agents and agent.agent_id not in unit.eligible_agents:
                continue
            if not unit.required_capabilities.issubset(agent.capabilities):
                continue
            candidates.append(agent)
        if not candidates:
            raise ValueError(f"no eligible agent for task unit {unit.unit_id!r}")
        return tuple(sorted(candidates, key=lambda agent: agent.agent_id))

    @staticmethod
    def _context_for(
        task: str, unit: TaskUnit, outputs: dict[str, str]
    ) -> Context:
        return {
            TASK_CONTEXT_KEY: task,
            **{dependency: outputs[dependency] for dependency in unit.dependencies},
        }
