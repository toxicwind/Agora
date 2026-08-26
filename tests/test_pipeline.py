import unittest

from agora import (
    Agora,
    AuctionConfig,
    CostProfile,
    FunctionAgent,
    IdentityCalibrator,
    OnlineLogitCalibrator,
    StaticPlanner,
    TASK_CONTEXT_KEY,
    TaskUnit,
)


class PipelineTests(unittest.TestCase):
    def test_dependencies_are_passed_to_later_units(self):
        units = [
            TaskUnit("first", "First"),
            TaskUnit("second", "Second", dependencies=("first",)),
        ]

        agent = FunctionAgent(
            "agent",
            confidence=lambda unit, context: 0.8,
            execute=lambda unit, context: (
                "seed" if unit.unit_id == "first" else context["first"] + ":done"
            ),
            cost=CostProfile(0.1, 0.1, 100.0),
        )
        result = Agora(
            planner=StaticPlanner(units),
            agents=[agent],
            calibrator=IdentityCalibrator(),
            auction=AuctionConfig(),
        ).run("task")

        self.assertEqual(result.final_answer, "seed:done")

    def test_capability_filtering(self):
        unit = TaskUnit(
            "u", "Retrieve", required_capabilities=frozenset({"retrieval"})
        )
        agents = [
            FunctionAgent(
                "retriever",
                confidence=lambda unit, context: 0.6,
                execute=lambda unit, context: "ok",
                cost=CostProfile(0.1, 0.1, 100.0),
                capabilities={"retrieval"},
            ),
            FunctionAgent(
                "reasoner",
                confidence=lambda unit, context: 0.99,
                execute=lambda unit, context: "wrong agent",
                cost=CostProfile(0.1, 0.1, 100.0),
                capabilities={"reasoning"},
            ),
        ]
        result = Agora(
            planner=StaticPlanner([unit]),
            agents=agents,
            calibrator=IdentityCalibrator(),
        ).run("task")
        self.assertEqual(result.unit_results[0].winner_id, "retriever")

    def test_original_task_is_available_to_agent(self):
        seen = []
        agent = FunctionAgent(
            "agent",
            confidence=lambda unit, context: 0.8,
            execute=lambda unit, context: seen.append(context[TASK_CONTEXT_KEY]) or "ok",
            cost=CostProfile(0.1, 0.1, 100.0),
        )
        Agora(
            planner=StaticPlanner([TaskUnit("u", "Solve")]),
            agents=[agent],
            calibrator=IdentityCalibrator(),
        ).run("original request")
        self.assertEqual(seen, ["original request"])

    def test_duplicate_agent_ids_are_rejected(self):
        def make_agent():
            return FunctionAgent(
                "duplicate",
                confidence=lambda unit, context: 0.8,
                execute=lambda unit, context: "ok",
                cost=CostProfile(0.1, 0.1, 100.0),
            )

        with self.assertRaisesRegex(ValueError, "unique"):
            Agora(
                planner=StaticPlanner([TaskUnit("u", "Solve")]),
                agents=[make_agent(), make_agent()],
                calibrator=IdentityCalibrator(),
            )

    def test_default_composer_keeps_all_terminal_outputs(self):
        units = [
            TaskUnit("root", "Root"),
            TaskUnit("left", "Left", dependencies=("root",)),
            TaskUnit("right", "Right", dependencies=("root",)),
        ]
        agent = FunctionAgent(
            "agent",
            confidence=lambda unit, context: 0.8,
            execute=lambda unit, context: unit.unit_id,
            cost=CostProfile(0.1, 0.1, 100.0),
        )
        result = Agora(
            planner=StaticPlanner(units),
            agents=[agent],
            calibrator=IdentityCalibrator(),
        ).run("task")
        self.assertIn("[left]\nleft", result.final_answer)
        self.assertIn("[right]\nright", result.final_answer)

    def test_verified_feedback_updates_online_calibrator(self):
        class AlwaysCorrect:
            def verify(self, unit, output, context):
                return True

        calibrator = OnlineLogitCalibrator(IdentityCalibrator(), learning_rate=0.1)
        agent = FunctionAgent(
            "agent",
            confidence=lambda unit, context: 0.6,
            execute=lambda unit, context: "ok",
            cost=CostProfile(0.1, 0.1, 100.0),
        )
        Agora(
            planner=StaticPlanner([TaskUnit("u", "Solve")]),
            agents=[agent],
            calibrator=calibrator,
            verifier=AlwaysCorrect(),
        ).run("task")
        self.assertNotEqual(calibrator.parameters_for("agent"), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
