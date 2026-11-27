"""Check that the greedy arm uses the same pending-work objective as Tabu."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balancers.strategies import MLQuboBatch
from balancers.tabu_search import (OneHotGreedySampler, OneHotTabuSampler,
                                   greedy_assignment, tabu_assignment)


class NoModel:
    def predict(self, _features):
        raise AssertionError("ML must be disabled in both arms")


class EmptyPoller:
    pass


NODES = [{"id": f"node-{name}"} for name in "abcde"]
CAPACITY = {node["id"]: speed for node, speed in zip(
    NODES, (1.0, .8, .65, .5, .4))}
TASKS = (90_000, 150_000, 210_000)


def objective(assignment, base, weights):
    load = list(base)
    for i, j in enumerate(assignment):
        load[j] += weights[i][j]
    return sum(load[j] ** 2 - base[j] ** 2 for j in range(len(base)))


class CaptureGreedy(OneHotGreedySampler):
    def sample(self, bqm, **kwargs):
        self.bqm = bqm
        return super().sample(bqm, **kwargs)


def check():
    greedy = MLQuboBatch(NODES, NoModel(), EmptyPoller(), CAPACITY,
                         use_ml_base=False, use_legacy_single_task=False,
                         pending_alpha=1.0, sa_num_reads=0)
    tabu = MLQuboBatch(NODES, NoModel(), EmptyPoller(), CAPACITY,
                       use_ml_base=False, use_legacy_single_task=False,
                       pending_alpha=1.0, sa_num_reads=0)
    for strategy in (greedy, tabu):
        strategy._pending_work["node-a"] = 120_000
        strategy._pending_work["node-c"] = 60_000
    sampler = CaptureGreedy(len(NODES))
    greedy.sampler = sampler
    tabu.sampler = OneHotTabuSampler(len(NODES))
    chosen_greedy = [NODES.index(node) for node, _ in greedy.select_batch(TASKS)]
    chosen_tabu = [NODES.index(node) for node, _ in tabu.select_batch(TASKS)]
    average = sum(TASKS) / len(TASKS)
    work = {"node-a": 120_000, "node-c": 60_000}
    base = [10.0 * work.get(node["id"], 0.0) /
            (average * CAPACITY[node["id"]]) for node in NODES]
    weights = [[10.0 * task / average / CAPACITY[node["id"]]
                for node in NODES] for task in TASKS]
    current = [0.0] * len(NODES)
    expected = []
    for row in weights:
        node = min(range(len(NODES)), key=lambda j:
                   2 * (base[j] + current[j]) * row[j] + row[j] ** 2)
        expected.append(node)
        current[node] += row[node]
    assert chosen_greedy == expected, (chosen_greedy, expected)
    assert objective(chosen_tabu, base, weights) <= objective(chosen_greedy, base, weights) + 1e-8
    assert not any(greedy.last_batch_info[f"qubo_L_{node['id']}"]
                   for node in NODES)
    assert all(abs(greedy.last_batch_info[f"qubo_B_{node['id']}"] - base[j]) < 1e-9
               for j, node in enumerate(NODES))
    bqm = sampler.bqm
    direct_greedy = greedy_assignment(dict(bqm.linear), dict(bqm.quadratic),
                                      len(TASKS), len(NODES))
    direct_tabu = tabu_assignment(dict(bqm.linear), dict(bqm.quadratic),
                                  len(TASKS), len(NODES))
    assert direct_greedy == chosen_greedy
    assert direct_tabu == chosen_tabu


if __name__ == "__main__":
    check()
    print("Greedy marginal cost and Tabu objective checked")
