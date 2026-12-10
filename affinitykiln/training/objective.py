"""Compute the exact implicit objective without materializing unobserved pairs.

The objective is the weighted implicit-feedback sum

    sum_observed c_ij (1 - u_i.v_j)^2 + sum_unobserved (u_i.v_j)^2
        + ridge (||U||^2 + ||V||^2)

The unobserved contribution is kept sparse through the shared item Gram matrix:
for a user it is u^T G u. Subtracting the observed s^2 = (u_i.v_j)^2 terms is done
inside one exact fsum per user so large opposing totals never cancel through plain
binary addition (that cancellation previously drove the reported batch loss below
zero even though every summand is non-negative).
"""
from math import fsum, isfinite
from ..numeric.gram import gram
from ..numeric.inner import dot

# Negatives smaller than this fraction of the summed magnitude are treated as
# floating-point round-off and clamped to the true mathematical floor of zero.
# With exact per-user summation a genuinely non-negative objective can only go
# negative through the shared Gram construction collapsing near-equal squares,
# which is always at round-off scale relative to the totals involved.
_NEGATIVE_ROUNDOFF = 1e-10


def loss(sparse, factors, confidence, ridge):
    if len(sparse.rows) != len(factors.users) or len(sparse.columns) != len(factors.items):
        raise ValueError("factor and interaction dimensions differ")
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    g = gram(factors.items)
    subtotals = []
    for user, row in zip(factors.users, sparse.rows):
        projected = tuple(dot(entry, user) for entry in g)
        terms = [dot(user, projected), ridge * dot(user, user)]
        for item, strength in row:
            score = dot(user, factors.items[item])
            terms.append(confidence.weight(strength) * (1.0 - score) ** 2 - score * score)
        # One exact sum keeps the unobserved baseline and the observed s^2
        # removals at full precision instead of cancelling two large totals.
        subtotals.append(fsum(terms))
    item_regularization = fsum(ridge * dot(item, item) for item in factors.items)
    total = fsum([*subtotals, item_regularization])
    if total < 0.0:
        magnitude = max(1.0, abs(fsum(subtotals)), abs(item_regularization))
        # The true objective is a sum of squares and a positive ridge term, so a
        # negative result can only be round-off in the shared Gram construction.
        if total >= -_NEGATIVE_ROUNDOFF * magnitude:
            return 0.0
    return total
