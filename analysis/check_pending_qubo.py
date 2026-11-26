"""Check that pending work enters B before a batch and leaves on completion."""

from balancers.strategies import MLQuboBatch
from balancers.tabu_search import OneHotTabuSampler


class ConstantModel:
    def __init__(self):
        self.calls = 0

    def predict(self, _features):
        self.calls += 1
        return [50.0]


class EmptyPoller:
    def get_stats(self, _node):
        return {"active_requests": 0, "avg_recent_latency_ms": 0.0}

    def get_staleness_ms(self, _node):
        return 0.0


NODES = [{"id": name} for name in ("node-a", "node-b", "node-c", "node-d", "node-e")]
SPEEDS = dict(zip((node["id"] for node in NODES), (1.0, .8, .65, .5, .4)))


def check(use_ml, alpha):
    model = ConstantModel()
    strategy = MLQuboBatch(
        NODES, model, EmptyPoller(), SPEEDS, use_ml_base=use_ml,
        use_legacy_single_task=False, pending_alpha=alpha,
        sa_num_reads=0, single_task_sampler=OneHotTabuSampler(len(NODES)))
    strategy.sampler = OneHotTabuSampler(len(NODES))
    first = strategy.select_batch([120_000])[0][0]["id"]
    second = strategy.select_batch([120_000])[0][0]["id"]
    info = strategy.last_batch_info
    if alpha:
        assert info[f"qubo_B_{first}"] > 0
        assert info[f"qubo_L_{first}"] == (5.0 if use_ml else 0.0)
    else:
        assert not any(strategy._pending_work.values())
    assert (model.calls > 0) == use_ml
    for node in (first, second):
        strategy.on_complete(node)
        strategy.on_work_complete(node, 120_000)
    assert not any(strategy._pending_work.values())
    assert not any(strategy._pending.values())
    strategy.select_batch([120_000])
    if alpha:
        assert all(strategy.last_batch_info[f"qubo_B_{node['id']}"] == 0
                   for node in NODES)


def check_multi_task_snapshot():
    strategy = MLQuboBatch(
        NODES, ConstantModel(), EmptyPoller(), SPEEDS,
        use_ml_base=False, use_legacy_single_task=False, pending_alpha=1.0,
        sa_num_reads=0, single_task_sampler=OneHotTabuSampler(len(NODES)))
    strategy.sampler = OneHotTabuSampler(len(NODES))
    first_sizes = [90_000, 150_000, 210_000]
    first = strategy.select_batch(first_sizes)
    assert all(strategy.last_batch_info[f"qubo_B_{node['id']}"] == 0
               for node in NODES), "Current tasks entered B before their own decision"
    first_work = {node["id"]: 0.0 for node in NODES}
    for size, (node, _predictions) in zip(first_sizes, first):
        first_work[node["id"]] += size
    assert all(abs(strategy._pending_work[node] - work) < 1e-6
               for node, work in first_work.items())

    second_sizes = [120_000, 180_000]
    second = strategy.select_batch(second_sizes)
    mean_second = sum(second_sizes) / len(second_sizes)
    for node in NODES:
        node_id = node["id"]
        expected = 10.0 * first_work[node_id] / (mean_second * SPEEDS[node_id])
        observed = strategy.last_batch_info[f"qubo_B_{node_id}"]
        assert abs(observed - expected) < 1e-9, (node_id, observed, expected)

    for size, (node, _predictions) in zip(first_sizes, first):
        strategy.on_complete(node["id"])
        strategy.on_work_complete(node["id"], size)
    second_work = {node["id"]: 0.0 for node in NODES}
    for size, (node, _predictions) in zip(second_sizes, second):
        second_work[node["id"]] += size
    assert all(abs(strategy._pending_work[node] - work) < 1e-6
               for node, work in second_work.items())
    strategy.select_batch([120_000])
    for node in NODES:
        node_id = node["id"]
        expected = 10.0 * second_work[node_id] / (120_000 * SPEEDS[node_id])
        observed = strategy.last_batch_info[f"qubo_B_{node_id}"]
        assert abs(observed - expected) < 1e-9, (node_id, observed, expected)


def check_split_batch():
    class SpyBatch(MLQuboBatch):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.snapshots = []

        def _solve_batch(self, task_sizes):
            self.snapshots.append(dict(self._pending_work))
            return super()._solve_batch(task_sizes)

    strategy = SpyBatch(
        NODES, ConstantModel(), EmptyPoller(), SPEEDS,
        use_ml_base=False, use_legacy_single_task=False, pending_alpha=1.0,
        sa_num_reads=0, single_task_sampler=OneHotTabuSampler(len(NODES)))
    strategy.sampler = OneHotTabuSampler(len(NODES))
    decisions = strategy.select_batch([120_000] * 9)
    assert len(strategy.snapshots) == 2
    assert not any(strategy.snapshots[0].values())
    first_eight = {node["id"]: 0.0 for node in NODES}
    for node, _predictions in decisions[:8]:
        first_eight[node["id"]] += 120_000
    assert strategy.snapshots[1] == first_eight


for ml in (False, True):
    for pending in (0.0, 1.0):
        check(ml, pending)
check_multi_task_snapshot()
check_split_batch()
try:
    MLQuboBatch(NODES, ConstantModel(), EmptyPoller(), SPEEDS, pending_alpha=1.0)
except ValueError:
    pass
else:
    raise AssertionError("Pending work must not use the legacy single-task path")
print("Pending-work accounting checked for all four variants")
