"""Invertible coordinate changes between same-version factor generations.

Each site keeps the full recommendation model locally but expresses its factor
table in site coordinates.  If item vectors transform as ``v_b = Q v_a`` for an
invertible matrix ``Q`` and user vectors transform as
``u_b = Q^{-T} u_a``, every local dot product (recommendation score) is
preserved.  ``Q`` may carry unequal per-axis scaling, rotations or any other
invertible linear change.  This module fits, composes, inverts and applies the
item-vector transform and derives the matching user-vector transform.
"""
from math import fsum
from ..numeric.gram import gram
from ..numeric.inner import norm

RANK_TOL = 1e-12


class RankDeficient(ValueError):
    """Overlapping item vectors do not span the whole factor space."""


def _spd_solve(matrix, columns):
    """Solve symmetric positive-definite ``matrix X = columns`` via LDL.

    ``columns`` is a sequence of right-hand sides.  Pivots that collapse
    relative to the largest diagonal mean the overlap cannot determine the
    transform uniquely, so :class:`RankDeficient` is raised instead of
    returning arbitrary numbers.
    """
    n = len(matrix)
    scale = max(matrix[i][i] for i in range(n)) or 1.0
    lower = [[0.0] * n for _ in range(n)]
    pivots = [0.0] * n
    for i in range(n):
        lower[i][i] = 1.0
        pivot = matrix[i][i] - fsum(lower[i][k] ** 2 * pivots[k] for k in range(i))
        if pivot <= RANK_TOL * scale:
            raise RankDeficient('overlapping item vectors do not span the factor space')
        pivots[i] = pivot
        for j in range(i + 1, n):
            lower[j][i] = (matrix[j][i]
                           - fsum(lower[j][k] * lower[i][k] * pivots[k] for k in range(i))) / pivot
    solutions = []
    for rhs in columns:
        forward = [0.0] * n
        backward = [0.0] * n
        for i in range(n):
            forward[i] = rhs[i] - fsum(lower[i][j] * forward[j] for j in range(i))
        for i in range(n - 1, -1, -1):
            backward[i] = (forward[i] / pivots[i]
                           - fsum(lower[j][i] * backward[j] for j in range(i + 1, n)))
        solutions.append(tuple(backward))
    return solutions


def fit_edge(rows_a, rows_b):
    """Fit ``Q`` mapping site-a overlap vectors onto site-b overlap vectors.

    The normal equations ``G_a Q^T = C_ab`` are symmetric positive definite
    only when the site-a overlap vectors span the full factor dimension.
    Returns the item transform ``Q`` such that ``Q v_a ~= v_b``.
    """
    if not rows_a or len(rows_a) != len(rows_b):
        raise ValueError('paired overlap vectors are required')
    dimension = len(rows_a[0])
    if dimension == 0 or any(len(v) != dimension for v in (*rows_a, *rows_b)):
        raise ValueError('inconsistent overlap vector dimensions')
    gram_a = gram(rows_a)
    cross = tuple(tuple(fsum(a[i] * b[j] for a, b in zip(rows_a, rows_b))
                        for j in range(dimension)) for i in range(dimension))
    # One right-hand side per output column; the solution rows are Q rows.
    return tuple(_spd_solve(gram_a, [[cross[i][j] for i in range(dimension)]
                                     for j in range(dimension)]))


def matvec(matrix, vector):
    """Apply a matrix to a column vector with order-stable summation."""
    return tuple(fsum(matrix[i][k] * vector[k] for k in range(len(vector)))
                 for i in range(len(matrix)))


def compose(q_ab, q_bc):
    """Compose transforms: ``v_c = Q_bc (Q_ab v_a)``."""
    dimension = len(q_ab)
    return tuple(tuple(fsum(q_bc[i][k] * q_ab[k][j] for k in range(dimension))
                       for j in range(dimension)) for i in range(dimension))


def gauss_solve(matrix, rhs):
    """Gaussian elimination with partial pivoting for a general square system."""
    n = len(matrix)
    work = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) <= RANK_TOL:
            raise ArithmeticError('singular coordinate system')
        work[col], work[pivot] = work[pivot], work[col]
        pivot_value = work[col][col]
        for row in range(n):
            if row == col:
                continue
            factor = work[row][col] / pivot_value
            if factor:
                for j in range(col, n + 1):
                    work[row][j] -= factor * work[col][j]
    return tuple(work[i][n] / work[i][i] for i in range(n))


def inverse(matrix):
    """Invert an invertible transform column by column."""
    dimension = len(matrix)
    columns = [gauss_solve(matrix, [1.0 if i == j else 0.0 for i in range(dimension)])
               for j in range(dimension)]
    return tuple(tuple(columns[j][i] for j in range(dimension)) for i in range(dimension))


def map_user(q_anchor_to_site, anchor_user):
    """Map the anchor user vector into site coordinates.

    With ``v_site = Q v_anchor`` score invariance requires
    ``u_site = Q^{-T} u_anchor``, i.e. solve ``Q^T u_site = u_anchor``.
    """
    dimension = len(q_anchor_to_site)
    transposed = [[q_anchor_to_site[j][i] for j in range(dimension)]
                  for i in range(dimension)]
    return gauss_solve(transposed, list(anchor_user))


def edge_residual(q_ab, rows_a, rows_b):
    """Worst relative item-vector reconstruction error across the overlap."""
    worst = 0.0
    for vector_a, vector_b in zip(rows_a, rows_b):
        predicted = matvec(q_ab, vector_a)
        scale = 1.0 + max(norm(vector_a), norm(vector_b))
        worst = max(worst, max(abs(x - y) for x, y in zip(predicted, vector_b)) / scale)
    return worst


def matrix_gap(q_one, q_two):
    """Relative maximum-entry distance between two candidate transforms."""
    scale = 1.0 + max(abs(x) for row in q_one for x in row)
    return max(abs(a - b) for row_one, row_two in zip(q_one, q_two)
               for a, b in zip(row_one, row_two)) / scale


def identity(dimension):
    return tuple(tuple(1.0 if i == j else 0.0 for j in range(dimension))
                 for i in range(dimension))
