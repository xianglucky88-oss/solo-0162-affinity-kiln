"""Apply observed confidence corrections to all-item ridge normal equations."""
from math import fsum


def equation(gram, factors, observed, confidence, ridge):
    k = len(gram)
    a = [list(row) for row in gram]
    for i in range(k):
        a[i][i] += ridge
    b = [0.0] * k
    for index, strength in observed:
        v = factors[index]
        c = confidence.weight(strength)
        # Exact accumulation keeps small component corrections visible when the
        # factor components span very different scales; plain += would round them
        # away against the large Gram diagonal entries.
        for i in range(k):
            b[i] = fsum([b[i], c * v[i]])
            for j in range(k):
                a[i][j] = fsum([a[i][j], (c - 1) * v[i] * v[j]])
    return a, b
