"""Train until a relative objective plateau while retaining accepted generations."""
from math import isfinite
from .round import update
from .objective import loss
def fit(sparse,initial,confidence,ridge=0.2,rounds=20,tolerance=1e-8):
    if not isinstance(rounds, int) or rounds < 0 or not isfinite(ridge) or ridge <= 0 or not isfinite(tolerance) or tolerance < 0:raise ValueError('invalid training controls')
    current=initial; history=[loss(sparse,current,confidence,ridge)]
    for _ in range(rounds):
        step=update(sparse,current,confidence,ridge)
        if step.loss>history[-1]+1e-9*max(1,history[-1]):raise ArithmeticError('objective increased')
        history.append(step.loss);current=step.factors
        if history[-2]-history[-1]<=tolerance*max(1,history[-2]):break
    return current,tuple(history)

