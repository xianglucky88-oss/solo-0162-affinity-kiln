"""Bounded alternative alternating update with one published generation."""
from ..numeric.gram import gram
from ..numeric.cg import solve_cg
from ..factors import Factors
from .objective import loss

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
    proposed = Factors(user_vectors, tuple(row.vector for row in items), old.generation + 1)
    after = loss(sparse, proposed, confidence, ridge)
    if after > before + 1e-9 * max(1.0, before):
        raise ArithmeticError('iterative update increased objective')
    return proposed, after, users, items
