"""Repeatable experiment harness.

The runner deliberately receives a simulation factory instead of trying to
mutate a live simulation between algorithms. A factory must accept keyword
arguments ``algorithm_name``, ``seed`` and ``simulation_parameters`` and
return either a SimulationController-like object or a completed result dict.
This keeps runs isolated and makes baseline wiring explicit.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Mapping


class ExperimentRunner:
    DEFAULT_ALGORITHMS = (
        "FPTAS-FACC + FASRA",
        "LRU + FASRA",
        "LFU + FASRA",
        "FPTAS-FACC + POS",
        "FPTAS-FACC + GRA",
    )

    def __init__(self, simulation_parameters, number_of_runs,
                 simulation_factory: Callable | None = None,
                 base_seed: int = 42):
        if not isinstance(number_of_runs, int) or number_of_runs <= 0:
            raise ValueError("number_of_runs must be a positive integer")
        if not isinstance(simulation_parameters, Mapping):
            raise TypeError("simulation_parameters must be a mapping")
        if simulation_factory is not None and not callable(simulation_factory):
            raise TypeError("simulation_factory must be callable")
        self.simulation_parameters = dict(simulation_parameters)
        self.number_of_runs = number_of_runs
        self.simulation_factory = simulation_factory
        self.base_seed = int(base_seed)
        self.algorithm_results = {}

    def run_algorithm(self, algorithm_name):
        if not isinstance(algorithm_name, str) or not algorithm_name.strip():
            raise ValueError("algorithm_name must be a non-empty string")
        if self.simulation_factory is None:
            raise RuntimeError(
                "A simulation_factory is required. It must build a fresh, "
                "independent simulation for each algorithm and seed."
            )

        runs = []
        for run_index in range(self.number_of_runs):
            seed = self.base_seed + run_index
            random.seed(seed)
            simulation = self.simulation_factory(
                algorithm_name=algorithm_name,
                seed=seed,
                simulation_parameters=dict(self.simulation_parameters),
            )
            if isinstance(simulation, Mapping):
                result = dict(simulation)
            elif hasattr(simulation, "run_simulation"):
                slots = self.simulation_parameters.get("total_slots")
                if not isinstance(slots, int) or slots <= 0:
                    raise ValueError(
                        "simulation_parameters['total_slots'] must be a "
                        "positive integer when the factory returns a simulation"
                    )
                result = simulation.run_simulation(slots)
            else:
                raise TypeError(
                    "simulation_factory must return a result mapping or an "
                    "object exposing run_simulation(total_slots)"
                )
            if not isinstance(result, Mapping):
                raise TypeError("Each simulation run must return a mapping")
            runs.append({"seed": seed, "metrics": dict(result)})

        summary = self._summarize_runs(runs)
        self.algorithm_results[algorithm_name] = {
            "runs": runs,
            "summary": summary,
        }
        return self.algorithm_results[algorithm_name]

    @staticmethod
    def _numeric_values(runs, key):
        values = []
        for run in runs:
            metrics = run["metrics"]
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(float(value)):
                    values.append(float(value))
        return values

    @classmethod
    def _summarize_runs(cls, runs):
        keys = sorted({
            key
            for run in runs
            for key, value in run["metrics"].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        })
        summary = {}
        for key in keys:
            values = cls._numeric_values(runs, key)
            if values:
                summary[key] = {
                    "mean": statistics.fmean(values),
                    "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "min": min(values),
                    "max": max(values),
                    "n": len(values),
                }
        return summary

    def run_all_baselines(self, algorithms=None):
        selected = tuple(algorithms or self.DEFAULT_ALGORITHMS)
        if not selected:
            raise ValueError("At least one algorithm must be specified")
        for algorithm in selected:
            self.run_algorithm(algorithm)
        return self.algorithm_results

    def compare_results(self):
        """Return comparable mean/std rows for metrics shared by all runs."""
        comparison = {}
        for algorithm, result in self.algorithm_results.items():
            comparison[algorithm] = result["summary"]
        return comparison
