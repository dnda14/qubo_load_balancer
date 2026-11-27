"""Deterministic one-hot tabu search for the existing batch QUBO."""

from types import SimpleNamespace


def greedy_assignment(linear, quadratic, num_tasks, num_nodes):
    """Construct a feasible assignment in task order using marginal QUBO energy."""
    if num_tasks < 1 or num_nodes < 1:
        return []
    edges = {(min(u, v), max(u, v)): bias
             for (u, v), bias in quadratic.items()}
    assignment = []
    selected = []
    for i in range(num_tasks):
        def incremental(j):
            variable = i * num_nodes + j
            return linear[variable] + sum(
                edges.get((min(variable, previous), max(variable, previous)), 0.0)
                for previous in selected)
        chosen = min(range(num_nodes), key=incremental)
        assignment.append(chosen)
        selected.append(i * num_nodes + chosen)
    return assignment


def tabu_assignment(linear, quadratic, num_tasks, num_nodes,
                    tenure=None, max_iterations=None, stall_limit=None):
    """Greedy start, best admissible move/swap, reverse-move tabu, aspiration."""
    if num_tasks < 1 or num_nodes < 1:
        return []
    tenure = max(2, num_tasks // 2) if tenure is None else tenure
    max_iterations = 10 * num_tasks if max_iterations is None else max_iterations
    stall_limit = 3 * num_tasks if stall_limit is None else stall_limit
    if min(tenure, max_iterations, stall_limit) < 1:
        raise ValueError("Tabu parameters must be positive")
    edges = {(min(u, v), max(u, v)): bias
             for (u, v), bias in quadratic.items()}

    def pair(u, v):
        return edges.get((min(u, v), max(u, v)), 0.0)

    def energy(assignment):
        selected = [i * num_nodes + j for i, j in enumerate(assignment)]
        return (sum(linear[v] for v in selected)
                + sum(pair(u, v) for i, u in enumerate(selected)
                      for v in selected[i + 1:]))

    current = greedy_assignment(linear, quadratic, num_tasks, num_nodes)
    best_assignment = list(current)
    best_energy = energy(current)
    tabu_until = {}
    stagnant = 0

    for iteration in range(1, max_iterations + 1):
        candidate_best = None
        candidate_energy = float("inf")
        candidate_changes = None

        def consider(candidate, changes):
            nonlocal candidate_best, candidate_energy, candidate_changes
            value = energy(candidate)
            blocked = any(tabu_until.get((task, new), 0) >= iteration
                          for task, _old, new in changes)
            if blocked and value >= best_energy - 1e-8:
                return
            if value < candidate_energy - 1e-8:
                candidate_best, candidate_energy = candidate, value
                candidate_changes = changes

        for i in range(num_tasks):
            old = current[i]
            for node in range(num_nodes):
                if node == old:
                    continue
                candidate = list(current)
                candidate[i] = node
                consider(candidate, ((i, old, node),))
        for i in range(num_tasks):
            for k in range(i + 1, num_tasks):
                if current[i] == current[k]:
                    continue
                candidate = list(current)
                candidate[i], candidate[k] = candidate[k], candidate[i]
                consider(candidate, ((i, current[i], candidate[i]),
                                     (k, current[k], candidate[k])))
        if candidate_best is None:
            break
        for task, old, _new in candidate_changes:
            tabu_until[(task, old)] = iteration + tenure
        current = candidate_best
        if candidate_energy < best_energy - 1e-8:
            best_assignment = list(current)
            best_energy = candidate_energy
            stagnant = 0
        else:
            stagnant += 1
            if stagnant >= stall_limit:
                break
    return best_assignment


class OneHotTabuSampler:
    """Adapter matching the sample interface used by MLQuboBatch."""

    def __init__(self, num_nodes):
        self.num_nodes = num_nodes

    def sample(self, bqm, **_kwargs):
        variables = len(bqm.variables)
        if variables % self.num_nodes:
            raise ValueError("QUBO variable count is not a whole number of tasks")
        assignment = tabu_assignment(
            dict(bqm.linear.items()), dict(bqm.quadratic.items()),
            variables // self.num_nodes, self.num_nodes)
        sample = {v: 0 for v in bqm.variables}
        for i, node in enumerate(assignment):
            sample[i * self.num_nodes + node] = 1
        return SimpleNamespace(first=SimpleNamespace(sample=sample))


class OneHotGreedySampler:
    """Use exactly Tabu's feasible initial construction, without local search."""

    def __init__(self, num_nodes):
        self.num_nodes = num_nodes

    def sample(self, bqm, **_kwargs):
        variables = len(bqm.variables)
        if variables % self.num_nodes:
            raise ValueError("QUBO variable count is not a whole number of tasks")
        assignment = greedy_assignment(
            dict(bqm.linear.items()), dict(bqm.quadratic.items()),
            variables // self.num_nodes, self.num_nodes)
        sample = {v: 0 for v in bqm.variables}
        for i, node in enumerate(assignment):
            sample[i * self.num_nodes + node] = 1
        return SimpleNamespace(first=SimpleNamespace(sample=sample))
