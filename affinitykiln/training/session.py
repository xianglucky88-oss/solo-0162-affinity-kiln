"""Train until a relative objective plateau while retaining accepted generations."""
from dataclasses import dataclass
from math import isfinite
from .round import update
from .objective import loss


@dataclass(frozen=True)
class TrainingResult:
    factors: object
    history: tuple
    converged: bool
    rounds_used: int

    # Backwards-compatible unpacking as (factors, history).
    def __iter__(self):
        yield self.factors
        yield self.history


def fit(sparse, initial, confidence, ridge=0.2, rounds=20, tolerance=1e-8, *, report=False):
    if not isinstance(rounds, int) or rounds < 0 or not isfinite(ridge) or ridge <= 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid training controls')
    current = initial
    history = [loss(sparse, current, confidence, ridge)]
    converged = False
    rounds_used = 0
    for rounds_used in range(1, rounds + 1):
        step = update(sparse, current, confidence, ridge)
        if step.loss > history[-1] + 1e-9 * max(1, history[-1]):
            raise ArithmeticError('objective increased')
        history.append(step.loss)
        current = step.factors
        if history[-2] - history[-1] <= tolerance * max(1, history[-2]):
            converged = True
            break
    # Exhausting the round budget without a plateau returns the current factors,
    # but converged stays False so an unfinished schedule is never published as
    # having met the requested accuracy.
    result = TrainingResult(current, tuple(history), converged, rounds_used)
    return result if report else (result.factors, result.history)
