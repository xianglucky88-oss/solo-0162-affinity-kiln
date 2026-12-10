"""Bounded alternative alternating update with one published generation."""
from dataclasses import dataclass
from ..numeric.gram import gram
from ..numeric.cg import solve_cg
from ..factors import Factors
from .objective import loss


@dataclass(frozen=True)
class BoundedRound:
    factors: Factors
    loss: float
    user_updates: tuple
    item_updates: tuple
    converged: bool

    # Backwards-compatible unpacking as (factors, loss, user_updates, item_updates).
    def __iter__(self):
        yield self.factors
        yield self.loss
        yield self.user_updates
        yield self.item_updates


def bounded_round(sparse, old, confidence, ridge, *, steps, tolerance=1e-9):
    before = loss(sparse, old, confidence, ridge)
    def update(rows, vectors, opposite):
        shared = gram(opposite)
        return tuple(solve_cg(shared, opposite, row, confidence, ridge, vector,
                              tolerance=tolerance, steps=steps)
                     for row, vector in zip(rows, vectors))
    users = update(sparse.rows, old.users, old.items)
    user_vectors = tuple(row.vector for row in users)
    items = update(sparse.columns, old.items, user_vectors)
    # The round only reached the requested accuracy when every half-solve did.
    converged = all(row.converged for row in (*users, *items))
    proposed = Factors(user_vectors, tuple(row.vector for row in items), old.generation + 1)
    after = loss(sparse, proposed, confidence, ridge)
    if after > before + 1e-9 * max(1.0, before):
        raise ArithmeticError('iterative update increased objective')
    return BoundedRound(proposed, after, users, items, converged)
