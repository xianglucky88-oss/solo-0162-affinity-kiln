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
    z = tuple(value / diagonal for value, diagonal in zip(r, scale))
    direction = z
    rz = dot(r, z)
    used = 0
    for used in range(1, steps + 1):
        if sqrt(dot(r, r)) <= target:
            used -= 1
            break
        applied = apply(direction)
        curvature = dot(direction, applied)
        if curvature <= 0:
            raise ArithmeticError('nonpositive normal equation curvature')
        alpha = rz / curvature
        x = tuple(value + alpha*d for value, d in zip(x, direction))
        r = tuple(b - ax for b, ax in zip(rhs, apply(x)))
        z = tuple(value / diagonal for value, diagonal in zip(r, scale))
        next_rz = dot(r, z)
        direction = tuple(value + (next_rz/rz)*d for value, d in zip(z, direction))
        rz = next_rz
    residual = sqrt(dot(r, r))
    return Iteration(x, used, residual, residual <= target)
