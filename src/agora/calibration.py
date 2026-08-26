"""Calibration interfaces without bundled datasets or fitted parameters."""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence

from .interfaces import ConfidenceCalibrator
from .types import TaskUnit


def _probability(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    return value


class IdentityCalibrator:
    """Explicit no-op baseline; use a fitted calibrator for paper-style runs."""

    def calibrate(
        self, agent_id: str, unit: TaskUnit, raw_confidence: float
    ) -> float:
        del agent_id, unit
        return _probability(raw_confidence)


class HistogramCalibrator:
    """Apply caller-supplied histogram-bin estimates.

    ``upper_bounds`` and ``values`` must have equal length. Each value is the
    calibrated probability for raw confidences up to its corresponding bound.
    Fitted bins are deliberately not distributed with this repository.
    """

    def __init__(self, upper_bounds: Sequence[float], values: Sequence[float]) -> None:
        if not upper_bounds or len(upper_bounds) != len(values):
            raise ValueError("upper_bounds and values must be non-empty and aligned")
        bounds = tuple(float(value) for value in upper_bounds)
        if any(left >= right for left, right in zip(bounds, bounds[1:])):
            raise ValueError("upper_bounds must be strictly increasing")
        if bounds[-1] < 1.0:
            raise ValueError("the final upper bound must cover 1.0")
        self._upper_bounds = bounds
        self._values = tuple(_probability(value) for value in values)

    def calibrate(
        self, agent_id: str, unit: TaskUnit, raw_confidence: float
    ) -> float:
        del agent_id, unit
        raw_confidence = _probability(raw_confidence)
        index = bisect.bisect_left(self._upper_bounds, raw_confidence)
        return self._values[min(index, len(self._values) - 1)]


class CalibratorBank:
    """Route calibration by agent, with an explicit fallback."""

    def __init__(
        self,
        calibrators: Mapping[str, ConfidenceCalibrator],
        *,
        fallback: ConfidenceCalibrator | None = None,
    ) -> None:
        self._calibrators = dict(calibrators)
        self._fallback = fallback

    def calibrate(
        self, agent_id: str, unit: TaskUnit, raw_confidence: float
    ) -> float:
        calibrator = self._calibrators.get(agent_id, self._fallback)
        if calibrator is None:
            raise KeyError(f"no calibrator registered for agent {agent_id!r}")
        return _probability(calibrator.calibrate(agent_id, unit, raw_confidence))


class OnlineLogitCalibrator:
    """Optional online refinement of a static calibrator.

    The update is applied only when the caller supplies reliable binary
    feedback. Without feedback this class is equivalent to its static base.
    """

    def __init__(
        self,
        base: ConfidenceCalibrator,
        *,
        learning_rate: float = 0.05,
        epsilon: float = 1e-6,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be in (0, 0.5)")
        self._base = base
        self._learning_rate = float(learning_rate)
        self._epsilon = float(epsilon)
        self._parameters: dict[str, tuple[float, float]] = {}

    def calibrate(
        self, agent_id: str, unit: TaskUnit, raw_confidence: float
    ) -> float:
        base_probability = _probability(
            self._base.calibrate(agent_id, unit, raw_confidence)
        )
        alpha, bias = self._parameters.get(agent_id, (1.0, 0.0))
        logit = self._logit(base_probability)
        return self._sigmoid(alpha * logit + bias)

    def update(
        self,
        agent_id: str,
        unit: TaskUnit,
        raw_confidence: float,
        correct: bool,
    ) -> None:
        base_probability = _probability(
            self._base.calibrate(agent_id, unit, raw_confidence)
        )
        alpha, bias = self._parameters.get(agent_id, (1.0, 0.0))
        logit = self._logit(base_probability)
        prediction = self._sigmoid(alpha * logit + bias)
        error = prediction - float(correct)
        alpha -= self._learning_rate * error * logit
        bias -= self._learning_rate * error
        self._parameters[agent_id] = (alpha, bias)

    def parameters_for(self, agent_id: str) -> tuple[float, float]:
        return self._parameters.get(agent_id, (1.0, 0.0))

    def _logit(self, value: float) -> float:
        clipped = min(max(value, self._epsilon), 1.0 - self._epsilon)
        return math.log(clipped / (1.0 - clipped))

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            factor = math.exp(-value)
            return 1.0 / (1.0 + factor)
        factor = math.exp(value)
        return factor / (1.0 + factor)
