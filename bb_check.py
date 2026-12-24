import numpy as np

def circ_shift(n, a):
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, (i + a) % n] = 1
    return M

def poly_mat(terms, l, m):
    M = np.zeros((l * m, l * m), dtype=int)
    for (a, b) in terms:
        M = (M + np.kron(circ_shift(l, a), circ_shift(m, b))) % 2
    return M

def gf2_rank(A):
    A = (A.copy() & 1).astype(np.int64)
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
        if r == rows:
            break
    return r

# Bravyi et al. 2024, gross-code polynomials: A = x^3 + y + y^2 ; B = y^3 + x + x^2
Aterms = [(3, 0), (0, 1), (0, 2)]
Bterms = [(0, 3), (1, 0), (2, 0)]

for (l, m) in [(6, 6), (12, 6), (6, 12), (12, 12)]:
    A = poly_mat(Aterms, l, m)
    B = poly_mat(Bterms, l, m)
    HX = np.hstack([A, B])
    HZ = np.hstack([B.T, A.T])
    orth = bool(np.all((HX @ HZ.T) % 2 == 0))
    rx = gf2_rank(HX)
    rz = gf2_rank(HZ)
    n = HX.shape[1]
    k = n - rx - rz
    print(f"l={l} m={m} n={n} rankX={rx} rankZ={rz} k={k} orth={orth} "
          f"HXrowwt={sorted(set(HX.sum(axis=1).tolist()))} HZrowwt={sorted(set(HZ.sum(axis=1).tolist()))}")
