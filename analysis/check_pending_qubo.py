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


for ml in (False, True):
    for pending in (0.0, 1.0):
        check(ml, pending)
print("Pending-work accounting checked for all four variants")
