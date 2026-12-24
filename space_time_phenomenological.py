"""Colleague RQ4 proxy (Stim unavailable on this platform):
phenomenological repeated-rounds (space-time) decoding for BB codes.
Faults: data errors per round (persist) with prob pd, measurement errors
per round with prob pm. Detectors d_0 = meas_0, d_r = meas_r XOR meas_{r-1}.
Space-time parity matrix columns:
  data fault (r,k): H column k in detector-round r only (persistent error
    appears in all subsequent measurements, so only the transition flips)
  meas fault (r,a): detector (r,a) and (r+1,a) (except last round: only (r,a))
Decoding: batched Min-Sum syndrome BP (alpha=0.875) + RREF GE fill.
Logical failure at end: accumulated data error (XOR over rounds) label diff.
"""
import json, os, time
import numpy as np

BASE = os.path.dirname(os.path.join(BASE, "..")) if False else os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(BASE, "osd_subset.py")).read().split("def run_subset")[0]
exec(src, globals())  # build_bb, Sector, gf2_rref_transform, dual_matrix, rng utilities

def build_spacetime(P, R):
    m, n = P.shape
    D = R * m
    V = R * n + R * m
    St = np.zeros((D, V), dtype=np.int64)
    for r in range(R):
        St[r*m:(r+1)*m, r*n:(r+1)*n] = P
        for a in range(m):
            St[r*m+a, R*n + r*m + a] ^= 1
            if r + 1 < R:
                St[(r+1)*m+a, R*n + r*m + a] ^= 1
    return St

def make_projector(P):
    Rr, E, pivots = gf2_rref_transform(P)
    rank = len(pivots)
    n = P.shape[1]
    free = [c for c in range(n) if c not in set(pivots)]
    Rp = Rr[:rank]; Ep = E[:rank]
    def project(syn, X0):
        X = X0.copy()
        rhs = (syn @ Ep.T) % 2
        X[:, pivots] = (rhs + (X0[:, free] @ Rp[:, free].T) % 2) % 2
        return X
    return project

def bp_st_batch(P, syn, L0vec, iters=30, alpha=0.875):
    F = syn.shape[0]; m, n = P.shape
    edges = [(i, j) for i in range(m) for j in np.where(P[i])[0]]
    eidx = {e: k for k, e in enumerate(edges)}; E_ = len(edges)
    chk_edges = [np.where(P[i])[0] for i in range(m)]
    c2v = np.zeros((F, E_)); v2c = np.zeros((F, E_))
    tot = np.broadcast_to(L0vec, (F, n)).copy()
    for _ in range(iters):
        for k, (i, j) in enumerate(edges):
            v2c[:, k] = tot[:, j] - c2v[:, k]
        for i in range(m):
            js = chk_edges[i]
            if len(js) == 0: continue
            msgs = np.stack([v2c[:, eidx[(i, j)]] for j in js], axis=1)
            sgn = np.sign(msgs); sgn[sgn == 0] = 1
            mags = np.abs(msgs); order = np.argsort(mags, axis=1)
            min1 = np.take_along_axis(mags, order[:, :1], axis=1)[:, 0]
            min2 = np.take_along_axis(mags, order[:, 1:2], axis=1)[:, 0] if msgs.shape[1] > 1 else min1
            argmin = order[:, 0]
            prod = np.prod(sgn, axis=1)
            parity_sign = np.where(syn[:, i] == 1, -1.0, 1.0)
            for t, j in enumerate(js):
                mag = np.where(argmin == t, min2, min1)
                c2v[:, eidx[(i, j)]] = alpha * parity_sign * prod * sgn[:, t] * mag
        tot = np.broadcast_to(L0vec, (F, n)).copy()
        for (i, j) in edges:
            tot[:, j] += c2v[:, eidx[(i, j)]]
    return (tot < 0).astype(np.int64), tot

def lift_stats(F):
    pj = F.mean(axis=0)
    joint = (F.T.astype(float) @ F) / F.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        lift = joint / np.outer(pj, pj)
    off = ~np.eye(F.shape[1], dtype=bool)
    lo = lift[off]; lo = lo[np.isfinite(lo)]
    bursts = F.sum(axis=1)
    return {"mean_lift": float(np.mean(lo)), "max_lift": float(np.max(lo)),
            "Pge2": float(np.mean(bursts >= 2)), "block": float(np.mean(bursts > 0)),
            "Ewrong": float(bursts.mean())}

results = {}
rng2 = np.random.default_rng(60606)
for (l, m_, R, trials, label) in [(6, 6, 6, 800, "BB72_R6"), (12, 6, 4, 600, "BB144_R4")]:
    HX, HZ = build_bb(l, m_)
    n = HX.shape[1]
    secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
    DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
    recs = []
    for (pd, pm) in [(0.01, 0.01), (0.02, 0.02)]:
        Fall = []
        conv_all = []
        for (sector, Dmat) in [(secX, DX), (secZ, DZ)]:
            P = sector.P; mm = P.shape[0]
            St = build_spacetime(P, R)
            project = make_projector(St)
            V = St.shape[1]
            L0vec = np.concatenate([np.full(R * n, np.log((1-pd)/pd)), np.full(R * mm, np.log((1-pm)/pm))])
            done = 0
            while done < trials:
                F = min(250, trials - done)
                faults = np.zeros((F, V), dtype=np.int64)
                faults[:, :R*n] = (rng2.random((F, R*n)) < pd).astype(np.int64)
                faults[:, R*n:] = (rng2.random((F, R*mm)) < pm).astype(np.int64)
                syn = (faults @ St.T) % 2
                hard, tot = bp_st_batch(St, syn, L0vec, iters=30)
                conv_all.append(np.all((hard @ St.T) % 2 == syn, axis=1))
                est = project(syn, hard)
                acc_true = faults[:, :R*n].reshape(F, R, n).sum(axis=1) % 2
                acc_est = est[:, :R*n].reshape(F, R, n).sum(axis=1) % 2
                lab_true = (acc_true @ Dmat.T) % 2; lab_est = (acc_est @ Dmat.T) % 2
                Fall.append((lab_true != lab_est).astype(np.int64))
                done += F
        Fm = np.vstack(Fall); conv = np.concatenate(conv_all)
        st = lift_stats(Fm)
        rec = {"pd": pd, "pm": pm, "R": R, "n_sector_trials": int(Fm.shape[0]),
               "BP_converged_frac": float(conv.mean()), **st}
        recs.append(rec)
        print(f"[{label}] pd={pm} pm={pm}: converged={conv.mean():.3f} block={st['block']:.4f} "
              f"Ewrong={st['Ewrong']:.3f} liftmean={st['mean_lift']:.2f} liftmax={st['max_lift']:.1f} Pge2={st['Pge2']:.4f}", flush=True)
    results[label] = recs

json.dump(results, open(os.path.join(OUT, "results_spacetime.json"), "w"), indent=2)
print("DONE spacetime phenomenological")
