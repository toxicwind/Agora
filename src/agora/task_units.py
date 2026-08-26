"""Dependency-aware task graphs and conservative task-unit extraction."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .types import TaskUnit


@dataclass(frozen=True, slots=True)
class PlanNode:
    node_id: str
    instruction: str
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    required_capabilities: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.node_id.strip() or not self.instruction.strip():
            raise ValueError("plan nodes require a non-empty id and instruction")
        object.__setattr__(self, "reads", frozenset(self.reads))
        object.__setattr__(self, "writes", frozenset(self.writes))
        object.__setattr__(
            self, "required_capabilities", frozenset(self.required_capabilities)
        )


@dataclass(frozen=True, slots=True)
class PlanEdge:
    source: str
    target: str
    kind: str = "data"

    def __post_init__(self) -> None:
        if self.kind not in {"data", "control"}:
            raise ValueError("edge kind must be 'data' or 'control'")


@dataclass(frozen=True, slots=True)
class TaskGraph:
    nodes: tuple[PlanNode, ...]
    edges: tuple[PlanEdge, ...] = ()
    _by_id: Mapping[str, PlanNode] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        edges = tuple(self.edges)
        by_id = {node.node_id: node for node in nodes}
        if len(by_id) != len(nodes):
            raise ValueError("task graph contains duplicate node ids")
        for edge in edges:
            if edge.source not in by_id or edge.target not in by_id:
                raise ValueError("task graph edge references an unknown node")
            if edge.source == edge.target:
                raise ValueError("task graph cannot contain self-edges")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "_by_id", by_id)
        _topological_node_ids(self)

    def node(self, node_id: str) -> PlanNode:
        return self._by_id[node_id]


def _topological_node_ids(graph: TaskGraph) -> tuple[str, ...]:
    successors: dict[str, set[str]] = defaultdict(set)
    indegree = {node.node_id: 0 for node in graph.nodes}
    for edge in graph.edges:
        if edge.target not in successors[edge.source]:
            successors[edge.source].add(edge.target)
            indegree[edge.target] += 1
    ready = sorted(node_id for node_id, degree in indegree.items() if degree == 0)
    ordered: list[str] = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for successor in sorted(successors[current]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
        ready.sort()
    if len(ordered) != len(graph.nodes):
        raise ValueError("task graph contains a cycle")
    return tuple(ordered)


MergeGate = Callable[[tuple[PlanNode, ...]], bool]


class TaskUnitExtractor:
    """Merge coupled plan nodes when structure and agent capability permit.

    A pair is a candidate when it has shared I/O, sufficient instruction-token
    Jaccard similarity, or an explicit control edge. ``savings_gate`` supplies
    the caller's task-specific cost criterion. No dataset-derived threshold is
    bundled.
    """

    def __init__(
        self,
        agent_capabilities: Mapping[str, Iterable[str]],
        *,
        savings_gate: MergeGate,
        bandwidth: int = 2,
        jaccard_threshold: float = 0.6,
    ) -> None:
        if bandwidth < 1:
            raise ValueError("bandwidth must be at least 1")
        if not 0.0 <= jaccard_threshold <= 1.0:
            raise ValueError("jaccard_threshold must be in [0, 1]")
        self._agent_capabilities = {
            agent_id: frozenset(capabilities)
            for agent_id, capabilities in agent_capabilities.items()
        }
        self._bandwidth = int(bandwidth)
        self._jaccard_threshold = float(jaccard_threshold)
        self._savings_gate = savings_gate

    def extract(self, graph: TaskGraph) -> tuple[TaskUnit, ...]:
        parent = {node.node_id: node.node_id for node in graph.nodes}

        def find(node_id: str) -> str:
            while parent[node_id] != node_id:
                parent[node_id] = parent[parent[node_id]]
                node_id = parent[node_id]
            return node_id

        def components() -> dict[str, set[str]]:
            groups: dict[str, set[str]] = defaultdict(set)
            for node in graph.nodes:
                groups[find(node.node_id)].add(node.node_id)
            return groups

        candidates = self._candidate_pairs(graph)
        for left, right in candidates:
            left_root, right_root = find(left), find(right)
            if left_root == right_root:
                continue
            merged_ids = components()[left_root] | components()[right_root]
            merged_nodes = tuple(
                graph.node(node_id) for node_id in sorted(merged_ids)
            )
            if not self._savings_gate(merged_nodes):
                continue
            if not self._has_capable_agent(merged_nodes):
                continue
            previous = parent[right_root]
            parent[right_root] = left_root
            if not _contracted_acyclic(graph, components(), find):
                parent[right_root] = previous

        order = _topological_node_ids(graph)
        order_index = {node_id: index for index, node_id in enumerate(order)}
        groups = list(components().values())
        groups.sort(key=lambda group: min(order_index[node_id] for node_id in group))
        unit_id_for_node: dict[str, str] = {}
        unit_specs: list[tuple[str, set[str]]] = []
        for group in groups:
            unit_id = "+".join(sorted(group, key=order_index.get))
            unit_specs.append((unit_id, group))
            for node_id in group:
                unit_id_for_node[node_id] = unit_id

        dependencies: dict[str, set[str]] = defaultdict(set)
        for edge in graph.edges:
            source_unit = unit_id_for_node[edge.source]
            target_unit = unit_id_for_node[edge.target]
            if source_unit != target_unit:
                dependencies[target_unit].add(source_unit)

        units: list[TaskUnit] = []
        for unit_id, group in unit_specs:
            nodes = [graph.node(node_id) for node_id in sorted(group, key=order_index.get)]
            requirements = frozenset().union(
                *(node.required_capabilities for node in nodes)
            )
            eligible = frozenset(
                agent_id
                for agent_id, capabilities in self._agent_capabilities.items()
                if requirements.issubset(capabilities)
            )
            units.append(
                TaskUnit(
                    unit_id=unit_id,
                    instruction="\n".join(node.instruction for node in nodes),
                    dependencies=tuple(sorted(dependencies[unit_id])),
                    required_capabilities=requirements,
                    eligible_agents=eligible,
                    metadata={"plan_nodes": tuple(node.node_id for node in nodes)},
                )
            )
        return tuple(units)

    def _candidate_pairs(self, graph: TaskGraph) -> tuple[tuple[str, str], ...]:
        control_pairs = {
            frozenset((edge.source, edge.target))
            for edge in graph.edges
            if edge.kind == "control"
        }
        pairs: list[tuple[str, str]] = []
        nodes = sorted(graph.nodes, key=lambda node: node.node_id)
        for index, left in enumerate(nodes):
            for right in nodes[index + 1 :]:
                shared_io = self._shares_clean_data_path(graph, left, right)
                similar = _jaccard(left.instruction, right.instruction) >= self._jaccard_threshold
                controlled = frozenset((left.node_id, right.node_id)) in control_pairs
                if shared_io or similar or controlled:
                    pairs.append((left.node_id, right.node_id))
        return tuple(pairs)

    def _shares_clean_data_path(
        self, graph: TaskGraph, left: PlanNode, right: PlanNode
    ) -> bool:
        for source, target in ((left, right), (right, left)):
            shared = source.writes & target.reads
            if shared and _has_clean_path(
                graph,
                source.node_id,
                target.node_id,
                shared,
                self._bandwidth,
            ):
                return True
        return False

    def _has_capable_agent(self, nodes: Sequence[PlanNode]) -> bool:
        requirements = frozenset().union(
            *(node.required_capabilities for node in nodes)
        )
        return any(
            requirements.issubset(capabilities)
            for capabilities in self._agent_capabilities.values()
        )


class GraphPlanner:
    """Adapt a graph-producing planner into the pipeline's TaskUnit planner."""

    def __init__(
        self,
        graph_planner: Callable[[str], TaskGraph],
        extractor: TaskUnitExtractor,
    ) -> None:
        self._graph_planner = graph_planner
        self._extractor = extractor

    def plan(self, task: str) -> tuple[TaskUnit, ...]:
        return self._extractor.extract(self._graph_planner(task))


def _tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE))


def _jaccard(left: str, right: str) -> float:
    left_tokens, right_tokens = _tokens(left), _tokens(right)
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union)


def _has_clean_path(
    graph: TaskGraph,
    source: str,
    target: str,
    shared_artifacts: frozenset[str],
    bandwidth: int,
) -> bool:
    successors: dict[str, set[str]] = defaultdict(set)
    for edge in graph.edges:
        successors[edge.source].add(edge.target)
    queue = deque([(source, 0)])
    visited = {source}
    while queue:
        current, distance = queue.popleft()
        if distance >= bandwidth:
            continue
        for successor in successors[current]:
            if successor == target:
                return True
            if successor in visited:
                continue
            node = graph.node(successor)
            if (node.reads | node.writes) & shared_artifacts:
                continue
            visited.add(successor)
            queue.append((successor, distance + 1))
    return False


def _contracted_acyclic(
    graph: TaskGraph,
    groups: Mapping[str, set[str]],
    find: Callable[[str], str],
) -> bool:
    del groups
    successors: dict[str, set[str]] = defaultdict(set)
    vertices = {find(node.node_id) for node in graph.nodes}
    indegree = {vertex: 0 for vertex in vertices}
    for edge in graph.edges:
        source, target = find(edge.source), find(edge.target)
        if source == target or target in successors[source]:
            continue
        successors[source].add(target)
        indegree[target] += 1
    ready = deque(vertex for vertex, degree in indegree.items() if degree == 0)
    visited = 0
    while ready:
        current = ready.popleft()
        visited += 1
        for successor in successors[current]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    return visited == len(vertices)
