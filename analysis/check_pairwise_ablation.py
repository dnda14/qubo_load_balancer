"""Small model check: the ablation removes only cross-task same-node terms."""

import dimod
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from balancers.strategies import MLQuboBatch


class Model:
    def predict(self, _features):
        return [50.0]


class Poller:
    def get_stats(self, _node_id):
        return {"active_requests": 0, "avg_recent_latency_ms": 50.0}

    def get_staleness_ms(self, _node_id):
        return 0.0


class CaptureSampler:
    def sample(self, bqm, num_reads):
        self.bqm = bqm
        self.num_reads = num_reads
        return dimod.ExactSolver().sample(bqm)


def build(include_pairwise):
    nodes = [{"id": "a"}, {"id": "b"}]
    strategy = MLQuboBatch(nodes, Model(), Poller(), {"a": 1.0, "b": 0.5},
                           include_pairwise=include_pairwise)
    capture = CaptureSampler()
    strategy.sampler = capture
    strategy.select_batch([100, 100])
    return capture


joint = build(True)
independent = build(False)
assert joint.num_reads == independent.num_reads == 20
assert dict(joint.bqm.linear) == dict(independent.bqm.linear)
assert joint.bqm.get_quadratic(0, 1) == independent.bqm.get_quadratic(0, 1)
assert joint.bqm.get_quadratic(2, 3) == independent.bqm.get_quadratic(2, 3)
assert joint.bqm.get_quadratic(0, 2) == 200.0
assert joint.bqm.get_quadratic(1, 3) == 800.0
assert independent.bqm.get_quadratic(0, 2, default=0) == 0
assert independent.bqm.get_quadratic(1, 3, default=0) == 0
print("Pairwise ablation modifies only the cross-task same-node coefficients.")
