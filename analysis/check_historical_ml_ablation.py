"""Check that the historical ablation changes only the ML cross term for K>=2."""

from types import SimpleNamespace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balancers.strategies import MLQuboBatch


class Model:
    def __init__(self):
        self.calls = 0
        self.predictions = []

    def predict(self, matrix):
        self.calls += 1
        prediction = 50.0 + float(matrix[0][5]) / 1000.0
        self.predictions.append(prediction)
        return [prediction]


class Poller:
    def get_stats(self, node_id):
        return {"active_requests": 0, "avg_recent_latency_ms": 0.0}

    def get_staleness_ms(self, node_id):
        return 0.0


class Sampler:
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.bqm = None

    def sample(self, bqm, **kwargs):
        self.bqm = bqm
        sample = {int(v): int(int(v) % self.num_nodes == 0)
                  for v in bqm.variables}
        return SimpleNamespace(first=SimpleNamespace(sample=sample))


def make_strategy(zero, model, sampler):
    nodes = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    capacity = {"a": 1.0, "b": 0.5, "c": 0.25}
    strategy = MLQuboBatch(nodes, model, Poller(), capacity,
                           zero_ml_objective_term=zero)
    strategy.sampler = sampler
    strategy.single_task_sampler = sampler
    return strategy


def check_joint():
    models = (Model(), Model())
    samplers = (Sampler(3), Sampler(3))
    strategies = [make_strategy(zero, model, sampler)
                  for zero, model, sampler in zip((False, True), models, samplers)]
    for strategy in strategies:
        strategy.select_batch([100.0, 200.0])
    assert models[0].calls == models[1].calls == 3
    assert models[0].predictions == models[1].predictions
    first, second = (sampler.bqm for sampler in samplers)
    assert dict(first.quadratic) == dict(second.quadratic)
    assert first.offset == second.offset
    expected = {}
    average = 150.0
    capacities = (1.0, 0.5, 0.25)
    for i, task in enumerate((100.0, 200.0)):
        for j, capacity in enumerate(capacities):
            w = 10.0 * task / average / capacity
            expected[i * 3 + j] = 2.0 * models[0].predictions[j] / 10.0 * w
    for variable, difference in expected.items():
        observed = first.linear[variable] - second.linear[variable]
        assert abs(observed - difference) < 1e-8, (variable, observed, difference)


def check_single():
    models = (Model(), Model())
    samplers = (Sampler(3), Sampler(3))
    strategies = [make_strategy(zero, model, sampler)
                  for zero, model, sampler in zip((False, True), models, samplers)]
    for strategy in strategies:
        strategy.select_batch([100.0])
    assert models[0].calls == models[1].calls == 3
    assert dict(samplers[0].bqm.linear) == dict(samplers[1].bqm.linear)
    assert dict(samplers[0].bqm.quadratic) == dict(samplers[1].bqm.quadratic)


if __name__ == "__main__":
    check_joint()
    check_single()
    print("Historical ML ablation checks passed")
