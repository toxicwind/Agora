# Agora

**Confidence-calibrated, auction-based task allocation for LLM agents.**

Agora decomposes a request into task units and allocates each unit to the
highest-scoring eligible agent. A bid combines calibrated success probability
with normalized monetary and latency cost:

```text
bid = calibrated_confidence ** gamma - beta * normalized_cost
```

The framework supports planner-generated graphs and benchmark-provided units.
It is provider-agnostic: model APIs, local models, and tools can be connected
through small Python callables.

## Quick start

```bash
python -m pip install -e .
python examples/minimal.py
```

The core pipeline is:

1. Produce a dependency graph and extract executable `TaskUnit` objects.
2. Collect one raw confidence from each eligible agent.
3. Apply a caller-supplied static calibrator, with optional online refinement.
4. Score bids and execute the winning agent for each unit.
5. Compose the unit outputs into a final answer.

`FunctionAgent` connects arbitrary confidence and execution functions.
Agent callbacks receive the original request under `TASK_CONTEXT_KEY` together
with completed dependency outputs.
`TaskUnitExtractor` implements shared-I/O, prompt-similarity, control-edge,
structural-validity, and capability checks. Its caller supplies the
task-specific savings gate; no fitted threshold is bundled.
`CalibratorBank` accepts fitted per-agent calibrators, while
`OnlineLogitCalibrator` can update them when a reliable verifier is available.
No provider SDK is required by the core package.
The included defaults and synthetic example are API conveniences, not the
paper's reproducibility configuration.

## Release scope

This repository is a clean framework preview accompanying the paper
*Agora: Enhancing LLM Agent Reasoning via Auction-Based Task Allocation*.
It contains the orchestration logic only. It intentionally excludes datasets,
calibration samples and checkpoints, model outputs, experiment results, and
credentials. The paper reports the experimental setup; complete runnable
configurations will accompany the fuller release.

Benchmark adapters, fuller reproducibility utilities, and expanded
documentation will be added in a later release. The citation entry will be
updated after the archival version is published.
