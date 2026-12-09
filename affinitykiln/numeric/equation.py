"""Apply observed confidence corrections to all-item ridge normal equations."""
def equation(gram,factors,observed,confidence,ridge):
    k=len(gram); a=[list(row) for row in gram]; b=[0.0]*k
    for i in range(k): a[i][i]+=ridge
    for index,strength in observed:
        v=factors[index]; c=confidence.weight(strength)
        for i in range(k):
            b[i]+=c*v[i]
            for j in range(k): a[i][j]+=(c-1)*v[i]*v[j]
    return a,b

