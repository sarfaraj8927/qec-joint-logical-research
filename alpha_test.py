import os, time
import numpy as np
BASE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(BASE, "bb_joint_research.py")).read().split("def run_code")[0]
exec(src, globals())

def bp_syndrome_alpha(P, syn, p, iters=30, alpha=1.0):
    F = syn.shape[0]; m, n = P.shape
    edges = [(i, j) for i in range(m) for j in np.where(P[i])[0]]
    eidx = {e: k for k, e in enumerate(edges)}; E = len(edges)
    chk_edges = [np.where(P[i])[0] for i in range(m)]
    L0 = float(np.log((1 - p) / p))
    c2v = np.zeros((F, E)); v2c = np.zeros((F, E)); tot = np.full((F, n), L0)
    for _ in range(iters):
        for k, (i, j) in enumerate(edges):
            v2c[:, k] = tot[:, j] - c2v[:, k]
        for i in range(m):
            js = chk_edges[i]
            msgs = np.stack([v2c[:, eidx[(i, j)]] for j in js], axis=1)
            sgn = np.sign(msgs); sgn[sgn == 0] = 1
            mags = np.abs(msgs); order = np.argsort(mags, axis=1)
            min1 = np.take_along_axis(mags, order[:, :1], axis=1)[:, 0]
            min2 = np.take_along_axis(mags, order[:, 1:2], axis=1)[:, 0]
            argmin = order[:, 0]
            prod = np.prod(sgn, axis=1)
            parity_sign = np.where(syn[:, i] == 1, -1.0, 1.0)
            for t, j in enumerate(js):
                mag = np.where(argmin == t, min2, min1)
                c2v[:, eidx[(i, j)]] = alpha * parity_sign * prod * sgn[:, t] * mag
        tot = np.full((F, n), L0)
        for (i, j) in edges:
            tot[:, j] += c2v[:, eidx[(i, j)]]
    return (tot < 0).astype(np.int64), tot

def dual_matrix(sector, other):
    A = (sector.reps @ other.reps.T) % 2
    return (gf2_inv(A.T) @ other.reps) % 2

HX, HZ = build_bb(12, 6)
secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
rng = np.random.default_rng(4242)
for alpha in [1.0, 0.875, 0.75, 0.625, 0.5]:
    for p in [0.03, 0.05]:
        block_fail = 0; tot_shots = 0; conv = 0
        for (sector, Dmat) in [(secX, DX), (secZ, DZ)]:
            P = sector.P
            e = (rng.random((500, 144)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_alpha(P, syn, p, iters=30, alpha=alpha)
            conv += int(np.sum(np.all((hard @ P.T) % 2 == syn, axis=1)))
            est = sector.project_batch(syn, hard)
            fail = np.any(((est @ Dmat.T) % 2) != ((e @ Dmat.T) % 2), axis=1)
            block_fail += int(fail.sum()); tot_shots += 500
        print(f"alpha={alpha} p={p}: BPconverge={conv/tot_shots:.3f} blockfail(GEfill)={block_fail/tot_shots:.4f}", flush=True)
print("DONE alpha test")
