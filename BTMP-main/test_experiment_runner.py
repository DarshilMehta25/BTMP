import pytest

from Classes.SimulationClasses.ExperimentRunner import ExperimentRunner


def test_runner_repeats_with_deterministic_seed_sequence_and_summarizes():
    seen = []

    def factory(*, algorithm_name, seed, simulation_parameters):
        seen.append((algorithm_name, seed, simulation_parameters["total_slots"]))
        return {"total_profit": float(seed), "completed": 2}

    runner = ExperimentRunner({"total_slots": 10000}, 3, factory, base_seed=7)
    result = runner.run_algorithm("test")

    assert [item[1] for item in seen] == [7, 8, 9]
    assert result["summary"]["total_profit"]["mean"] == 8.0
    assert result["summary"]["total_profit"]["stdev"] == 1.0
    assert result["summary"]["completed"]["mean"] == 2.0


def test_runner_requires_factory_and_valid_run_count():
    with pytest.raises(ValueError):
        ExperimentRunner({}, 0)
    with pytest.raises(RuntimeError):
        ExperimentRunner({}, 1).run_algorithm("test")


def test_runner_accepts_simulation_object():
    class Simulation:
        def run_simulation(self, slots):
            return {"total_slots": slots}

    runner = ExperimentRunner({"total_slots": 50}, 1,
                              lambda **kwargs: Simulation())
    assert runner.run_algorithm("test")["runs"][0]["metrics"]["total_slots"] == 50
