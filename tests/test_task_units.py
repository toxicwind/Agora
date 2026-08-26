import unittest

from agora import GraphPlanner, PlanEdge, PlanNode, TaskGraph, TaskUnitExtractor


class TaskUnitExtractorTests(unittest.TestCase):
    def setUp(self):
        self.capabilities = {"agent": {"retrieval", "reasoning"}}

    def extractor(self, **kwargs):
        return TaskUnitExtractor(
            self.capabilities,
            savings_gate=lambda nodes: True,
            **kwargs,
        )

    def test_shared_io_creates_candidate_unit(self):
        graph = TaskGraph(
            nodes=(
                PlanNode("a", "Find evidence", writes={"evidence"}),
                PlanNode("b", "Use facts", reads={"evidence"}),
            ),
            edges=(PlanEdge("a", "b"),),
        )
        units = self.extractor(jaccard_threshold=1.0).extract(graph)
        self.assertEqual(len(units), 1)

    def test_shared_output_name_alone_does_not_merge(self):
        graph = TaskGraph(
            nodes=(
                PlanNode("a", "Generate first view", writes={"answer"}),
                PlanNode("b", "Generate second view", writes={"answer"}),
            )
        )
        units = self.extractor(jaccard_threshold=1.0).extract(graph)
        self.assertEqual(len(units), 2)

    def test_control_edge_creates_candidate_unit(self):
        graph = TaskGraph(
            nodes=(PlanNode("a", "Choose path"), PlanNode("b", "Follow path")),
            edges=(PlanEdge("a", "b", "control"),),
        )
        units = self.extractor(jaccard_threshold=1.0).extract(graph)
        self.assertEqual(len(units), 1)

    def test_prompt_similarity_creates_candidate_unit(self):
        graph = TaskGraph(
            nodes=(
                PlanNode("a", "retrieve relevant scientific evidence"),
                PlanNode("b", "retrieve relevant scientific facts"),
            )
        )
        units = self.extractor(jaccard_threshold=0.5).extract(graph)
        self.assertEqual(len(units), 1)

    def test_capability_gate_blocks_unexecutable_merge(self):
        graph = TaskGraph(
            nodes=(
                PlanNode(
                    "a",
                    "Analyze item",
                    required_capabilities=frozenset({"retrieval"}),
                ),
                PlanNode(
                    "b",
                    "Analyze item deeply",
                    required_capabilities=frozenset({"vision"}),
                ),
            )
        )
        extractor = TaskUnitExtractor(
            {"retriever": {"retrieval"}, "vision": {"vision"}},
            savings_gate=lambda nodes: True,
            jaccard_threshold=0.5,
        )
        self.assertEqual(len(extractor.extract(graph)), 2)

    def test_data_reuse_respects_bandwidth(self):
        graph = TaskGraph(
            nodes=(
                PlanNode("a", "Produce evidence", writes={"evidence"}),
                PlanNode("b", "Intermediate step"),
                PlanNode("c", "Another intermediate step"),
                PlanNode("d", "Consume evidence", reads={"evidence"}),
            ),
            edges=(PlanEdge("a", "b"), PlanEdge("b", "c"), PlanEdge("c", "d")),
        )
        units = self.extractor(jaccard_threshold=1.0, bandwidth=2).extract(graph)
        self.assertEqual(len(units), 4)

    def test_savings_gate_can_reject_merge(self):
        graph = TaskGraph(
            nodes=(
                PlanNode("a", "Find evidence", writes={"evidence"}),
                PlanNode("b", "Use evidence", reads={"evidence"}),
            ),
            edges=(PlanEdge("a", "b"),),
        )
        extractor = TaskUnitExtractor(
            self.capabilities,
            savings_gate=lambda nodes: False,
            jaccard_threshold=1.0,
        )
        self.assertEqual(len(extractor.extract(graph)), 2)

    def test_non_latin_prompts_are_not_treated_as_empty(self):
        graph = TaskGraph(
            nodes=(PlanNode("a", "检索证据"), PlanNode("b", "计算答案"))
        )
        units = self.extractor(jaccard_threshold=1.0).extract(graph)
        self.assertEqual(len(units), 2)

    def test_graph_planner_adapts_graph_to_units(self):
        graph = TaskGraph(nodes=(PlanNode("a", "Do task"),))
        planner = GraphPlanner(lambda task: graph, self.extractor())
        self.assertEqual(planner.plan("request")[0].unit_id, "a")

    def test_cycle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            TaskGraph(
                nodes=(PlanNode("a", "A"), PlanNode("b", "B")),
                edges=(PlanEdge("a", "b"), PlanEdge("b", "a")),
            )


if __name__ == "__main__":
    unittest.main()
