"""Matrix-free preconditioned conjugate gradients for an implicit normal equation."""
from dataclasses import dataclass
from math import fsum, sqrt, isfinite
from .inner import dot

@dataclass(frozen=True)
class Iteration:
    vector: tuple[float, ...]
    steps: int
    residual: float
    converged: bool

# A residual that improves by less than this relative factor over two consecutive
# iterates has reached the floating-point floor of this system and cannot reach a
# tighter tolerance, so it must not be reported as converged.
_STALL_FACTOR = 1e-4


def solve_cg(gram, factors, observed, confidence, ridge, initial, *, tolerance=1e-9, steps=100):
    if not isfinite(ridge) or ridge <= 0 or not isfinite(tolerance) or tolerance <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError('invalid iterative solve controls')
    width = len(gram)
    if len(initial) != width:
        raise ValueError('invalid initial vector')
    corrections = tuple((factors[index], confidence.weight(strength)) for index, strength in observed)
    rhs = tuple(fsum(c * v[i] for v, c in corrections) for i in range(width))
    scale = tuple(ridge + gram[i][i] + fsum((c-1)*v[i]**2 for v, c in corrections) for i in range(width))
    def apply(x):
        projections = [(v, (c-1)*dot(v, x)) for v, c in corrections]
        return tuple(dot(gram[i], x) + ridge*x[i] + fsum(v[i]*s for v, s in projections) for i in range(width))
    x = tuple(initial)
    r = tuple(b - ax for b, ax in zip(rhs, apply(x)))
    target = tolerance * max(1.0, sqrt(dot(rhs, rhs)))
    residual = sqrt(dot(r, r))
    if residual <= target:
        return Iteration(x, 0, residual, True)
    z = tuple(value / diagonal for value, diagonal in zip(r, scale))
    direction = z
    rz = dot(r, z)
    used = 0
    stalled = False
    previous = residual
    for used in range(1, steps + 1):
        applied = apply(direction)
        curvature = dot(direction, applied)
        if curvature <= 0:
            raise ArithmeticError('nonpositive normal equation curvature')
        alpha = rz / curvature
        x = tuple(value + alpha*d for value, d in zip(x, direction))
        r = tuple(b - ax for b, ax in zip(rhs, apply(x)))
        residual = sqrt(dot(r, r))
        if residual <= target:
            return Iteration(x, used, residual, True)
        z = tuple(value / diagonal for value, diagonal in zip(r, scale))
        next_rz = dot(r, z)
        # Loss of positive-definite search geometry (or a stalled Jacobi correction)
        # means further iterations cannot meet the requested tolerance.
        if not (next_rz > 0.0) or residual >= previous * (1.0 - _STALL_FACTOR):
            stalled = True
            break
        direction = tuple(value + (next_rz/rz)*d for value, d in zip(z, direction))
        rz = next_rz
        previous = residual
    # Budget exhausted or stalled: return the best iterate but never claim the
    # requested accuracy was reached when the residual is still above target.
    return Iteration(x, used, residual, False if stalled or residual > target else True)
