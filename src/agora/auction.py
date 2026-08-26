"""Confidence-cost bid construction and winner selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .types import Bid, CostProfile


@dataclass(frozen=True, slots=True)
class AuctionConfig:
    """Global auction policy.

    The score is ``calibrated_confidence ** gamma - beta * normalized_cost``.
    """

    gamma: float = 0.5
    beta: float = 0.001
    reference_price: float = 3.0
    reference_throughput: float = 100.0
    price_weight: float = 0.7
    latency_weight: float = 0.3

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if self.beta < 0:
            raise ValueError("beta must be non-negative")
        if self.reference_price <= 0 or self.reference_throughput <= 0:
            raise ValueError("reference values must be positive")
        if self.price_weight < 0 or self.latency_weight < 0:
            raise ValueError("cost weights must be non-negative")
        if self.price_weight + self.latency_weight <= 0:
            raise ValueError("at least one cost weight must be positive")

    def normalized_cost(self, cost: CostProfile) -> float:
        price = min(
            (cost.input_price + cost.output_price) / self.reference_price, 1.0
        )
        latency = min(self.reference_throughput / cost.throughput, 1.0)
        total_weight = self.price_weight + self.latency_weight
        return (
            self.price_weight * price + self.latency_weight * latency
        ) / total_weight

    def score(self, calibrated_confidence: float, normalized_cost: float) -> float:
        if not 0.0 <= calibrated_confidence <= 1.0:
            raise ValueError("calibrated confidence must be in [0, 1]")
        if not 0.0 <= normalized_cost <= 1.0:
            raise ValueError("normalized cost must be in [0, 1]")
        return calibrated_confidence**self.gamma - self.beta * normalized_cost


def select_winner(bids: Iterable[Bid]) -> Bid:
    """Return the highest-scoring bid with deterministic agent-id tie-breaking."""

    collected = tuple(bids)
    if not collected:
        raise ValueError("cannot run an auction without bids")
    return min(collected, key=lambda bid: (-bid.score, bid.agent_id))

