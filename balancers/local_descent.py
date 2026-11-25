"""Deterministic one-hot local descent for the existing batch QUBO."""

from types import SimpleNamespace


def local_descent_assignment(linear, quadratic, num_tasks, num_nodes,
                             max_iterations=100):
    """Greedy feasible start, then best improving moves and pair swaps."""
    edges = {(min(u, v), max(u, v)): bias
             for (u, v), bias in quadratic.items()}

    def pair(u, v):
        return edges.get((min(u, v), max(u, v)), 0.0)

    def energy(assignment):
        selected = [i * num_nodes + j for i, j in enumerate(assignment)]
        return (sum(linear[v] for v in selected)
                + sum(pair(u, v) for i, u in enumerate(selected)
                      for v in selected[i + 1:]))

    assignment = [-1] * num_tasks
    selected = []
    for i in range(num_tasks):
        def incremental(j):
            variable = i * num_nodes + j
            return linear[variable] + sum(pair(variable, previous)
                                          for previous in selected)
        chosen = min(range(num_nodes), key=incremental)
        assignment[i] = chosen
        selected.append(i * num_nodes + chosen)

    current = energy(assignment)
    for _ in range(max_iterations):
        best = current
        candidate_best = None
        for i in range(num_tasks):
            old = assignment[i]
            for node in range(num_nodes):
                if node == old:
                    continue
                candidate = list(assignment)
                candidate[i] = node
                value = energy(candidate)
                if value < best - 1e-8:
                    best, candidate_best = value, candidate
        for i in range(num_tasks):
            for k in range(i + 1, num_tasks):
                if assignment[i] == assignment[k]:
                    continue
                candidate = list(assignment)
                candidate[i], candidate[k] = candidate[k], candidate[i]
                value = energy(candidate)
                if value < best - 1e-8:
                    best, candidate_best = value, candidate
        if candidate_best is None:
            break
        assignment, current = candidate_best, best
    return assignment


class OneHotLocalDescentSampler:
    """Adapter matching the sample interface used by MLQuboBatch."""

    def __init__(self, num_nodes):
        self.num_nodes = num_nodes

    def sample(self, bqm, **_kwargs):
        variables = len(bqm.variables)
        if variables % self.num_nodes:
            raise ValueError("QUBO variable count is not a whole number of tasks")
        assignment = local_descent_assignment(
            dict(bqm.linear.items()), dict(bqm.quadratic.items()),
            variables // self.num_nodes, self.num_nodes)
        sample = {v: 0 for v in bqm.variables}
        for i, node in enumerate(assignment):
            sample[i * self.num_nodes + node] = 1
        return SimpleNamespace(first=SimpleNamespace(sample=sample))
