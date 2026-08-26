"""Run a two-unit Agora pipeline without model APIs or external data."""

from agora import (
    Agora,
    AuctionConfig,
    CostProfile,
    FunctionAgent,
    IdentityCalibrator,
    StaticPlanner,
    TaskUnit,
)


units = [
    TaskUnit(
        "retrieve",
        "Retrieve the evidence needed to answer the question.",
        required_capabilities=frozenset({"retrieval"}),
    ),
    TaskUnit(
        "reason",
        "Reason over the retrieved evidence and give the final answer.",
        dependencies=("retrieve",),
        required_capabilities=frozenset({"reasoning"}),
    ),
]


def confidence(agent_id: str):
    values = {
        ("agent-a", "retrieve"): 0.82,
        ("agent-a", "reason"): 0.61,
        ("agent-b", "retrieve"): 0.66,
        ("agent-b", "reason"): 0.88,
    }
    return lambda unit, context: values[(agent_id, unit.unit_id)]


def execute(agent_id: str):
    def run(unit, context):
        if unit.unit_id == "retrieve":
            return f"evidence selected by {agent_id}"
        return f"answer by {agent_id}; context={context['retrieve']}"

    return run


agents = [
    FunctionAgent(
        "agent-a",
        confidence=confidence("agent-a"),
        execute=execute("agent-a"),
        cost=CostProfile(0.2, 0.8, 90.0),
        capabilities={"retrieval", "reasoning"},
    ),
    FunctionAgent(
        "agent-b",
        confidence=confidence("agent-b"),
        execute=execute("agent-b"),
        cost=CostProfile(0.4, 1.2, 75.0),
        capabilities={"retrieval", "reasoning"},
    ),
]

pipeline = Agora(
    planner=StaticPlanner(units),
    agents=agents,
    # This data-free example uses the explicit no-op baseline. Supply fitted
    # per-agent calibrators through CalibratorBank for paper-style allocation.
    calibrator=IdentityCalibrator(),
    auction=AuctionConfig(beta=0.001),
)

result = pipeline.run("Answer a question using retrieved evidence.")
for unit_result in result.unit_results:
    print(unit_result.unit.unit_id, "->", unit_result.winner_id)
print("final:", result.final_answer)

