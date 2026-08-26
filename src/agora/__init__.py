"""Agora: confidence-calibrated, auction-based task allocation."""

from .agents import FunctionAgent
from .auction import AuctionConfig, select_winner
from .calibration import (
    CalibratorBank,
    HistogramCalibrator,
    IdentityCalibrator,
    OnlineLogitCalibrator,
)
from .pipeline import Agora, TerminalUnitComposer
from .planning import CallablePlanner, StaticPlanner, topological_order
from .task_units import (
    GraphPlanner,
    PlanEdge,
    PlanNode,
    TaskGraph,
    TaskUnitExtractor,
)
from .types import Bid, CostProfile, RunResult, TASK_CONTEXT_KEY, TaskUnit, UnitResult

__all__ = [
    "Agora",
    "AuctionConfig",
    "Bid",
    "CallablePlanner",
    "CalibratorBank",
    "CostProfile",
    "FunctionAgent",
    "GraphPlanner",
    "HistogramCalibrator",
    "IdentityCalibrator",
    "OnlineLogitCalibrator",
    "PlanEdge",
    "PlanNode",
    "RunResult",
    "StaticPlanner",
    "TASK_CONTEXT_KEY",
    "TaskUnit",
    "TaskGraph",
    "TaskUnitExtractor",
    "TerminalUnitComposer",
    "UnitResult",
    "select_winner",
    "topological_order",
]
