"""Subset robustness check: reliability-ordered OSD-0 (bitset GE) vs fixed-pivot GE fill
on BB144, testing whether inter-logical correlations and Rule A/B differences persist
under a stronger decoder. Imports utilities from bb_joint_research (up to run_code)."""
import json, os, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(BASE, "bb_joint_research.py")).read().split("def run_code")[0]
exec(src, globals())

def dual_matrix(sector, other):
    A = (sector.reps @ other.reps.T) % 2
    ATinv = gf2_inv(A.T)
    assert ATinv is not None
    return (ATinv @ other.reps) % 2

def osd0_solve(col_ints, P, syn_row, hard_row, total_row, rank):
    m, n = P.shape
    order = np.argsort(np.abs(total_row))  # least reliable first -> pivot candidates
    # select independent pivot columns greedily from least reliable
    basis = {}
    pivots = []
    for j in order:
        x = int(col_ints[j])
        while x:
            p = x.bit_length() - 1
            if p not in basis:
                break
            x ^= basis[p]
        if x:
            basis[x.bit_length() - 1] = x
            pivots.append(int(j))
            if len(pivots) >= rank:
                break
    piv_set = set(pivots)
    free = [j for j in range(n) if j not in piv_set]
    x = hard_row.copy()
    # rhs for pivot subsystem
    rhs = (syn_row.copy() ^ ((P[:, free] @ hard_row[free]) % 2)) if free else syn_row.copy()
    # build augmented rows over pivot vars (bits 0..len(pivots)-1, rhs at bit len)
    npiv = len(pivots)
    rows = []
    Psub = P[:, pivots]
    for i in range(m):
        mask = 0
        row = Psub[i]
        idxs = np.where(row)[0]
        for t in idxs:
            mask |= (1 << int(t))
        if rhs[i]:
            mask |= (1 << npiv)
        rows.append(mask)
    # Gaussian elimination to RREF over pivot bits
    r = 0
    pivot_row_for_col = {}
    for c in range(npiv):
        sel = None
        for i in range(r, m):
            if (rows[i] >> c) & 1:
                sel = i; break
        if sel is None:
            continue
        rows[r], rows[sel] = rows[sel], rows[r]
        for i in range(m):
            if i != r and ((rows[i] >> c) & 1):
                rows[i] ^= rows[r]
        pivot_row_for_col[c] = r
        r += 1
        if r == m:
            break
    sol = x.copy()
    for cidx, j in enumerate(pivots):
        row = rows[pivot_row_for_col[cidx]]
        sol[j] = (row >> npiv) & 1
    return sol

def run_subset(l, m_, label, ps, trials_per_sector=500, seed=999):
    global rng
    rng = np.random.default_rng(seed)
    HX, HZ = build_bb(l, m_)
    n = HX.shape[1]
    secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
    DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
    supX = [np.where(DX[j])[0] for j in range(secX.k)]
    supZ = [np.where(DZ[j])[0] for j in range(secZ.k)]
    out = {"label": label, "n": int(n), "k": int(secX.k), "per_p": []}
    for p in ps:
        fGE = []; fOSD = []; fB = []
        t_osd = 0.0; n_osd = 0
        for (sector, Dmat, sups) in [(secX, DX, supX), (secZ, DZ, supZ)]:
            P = sector.P
            col_ints = []
            for j in range(n):
                v = 0
                for i in np.where(P[:, j])[0]:
                    v |= (1 << int(i))
                col_ints.append(v)
            done = 0
            while done < trials_per_sector:
                F = min(250, trials_per_sector - done)
                e = (rng.random((F, n)) < p).astype(np.int64)
                syn = (e @ P.T) % 2
                hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
                estGE = sector.project_batch(syn, hard)
                true_lab = (e @ Dmat.T) % 2
                q = 1.0 / (1.0 + np.exp(np.clip(tot, -30, 30)))
                tvals = 1 - 2 * q
                probsB = np.zeros((F, secX.k))
                for j in range(secX.k):
                    probsB[:, j] = (1 - np.prod(tvals[:, sups[j]], axis=1)) / 2
                labB = (probsB > 0.5).astype(np.int64)
                fB.append((labB != true_lab).astype(np.int64))
                fGE.append((((estGE @ Dmat.T) % 2) != true_lab).astype(np.int64))
                # OSD-0 per shot
                fO = np.zeros((F, secX.k), dtype=np.int64)
                for t in range(F):
                    t0 = time.perf_counter()
                    est = osd0_solve(col_ints, P, syn[t], hard[t], tot[t], sector.rank)
                    t_osd += time.perf_counter() - t0; n_osd += 1
                    assert np.all((P @ est) % 2 == syn[t])
                    fO[t] = (((est @ Dmat.T) % 2) != true_lab[t]).astype(np.int64)
                fOSD.append(fO)
                done += F
        def stats(f_list):
            Fm = np.vstack(f_list)
            pj = Fm.mean(axis=0)
            joint = (Fm.T @ Fm) / Fm.shape[0]
            with np.errstate(divide='ignore', invalid='ignore'):
                lift = joint / np.outer(pj, pj)
            off = ~np.eye(Fm.shape[1], dtype=bool)
            lo = lift[off]; lo = lo[np.isfinite(lo)]
            return {"block": float(np.mean(Fm.any(axis=1))), "exp_wrong": float(Fm.sum(axis=1).mean()),
                    "lift_mean": float(np.mean(lo)), "lift_max": float(np.max(lo)),
                    "per_logical": [float(x) for x in pj]}
        rec = {"p": p, "n_sector_trials": int(2 * trials_per_sector),
               "GEfixed": stats(fGE), "OSD0": stats(fOSD), "RuleB_marginal": stats(fB),
               "osd0_ms_per_call": (t_osd / max(n_osd, 1)) * 1000}
        out["per_p"].append(rec)
        print(f"[{label}] p={p} GE block={rec['GEfixed']['block']:.3f} OSD0 block={rec['OSD0']['block']:.3f} "
              f"B block={rec['RuleB_marginal']['block']:.3f} | Ewrong GE/OSD/B = "
              f"{rec['GEfixed']['exp_wrong']:.3f}/{rec['OSD0']['exp_wrong']:.3f}/{rec['RuleB_marginal']['exp_wrong']:.3f} | "
              f"liftmax GE={rec['GEfixed']['lift_max']:.2f} OSD={rec['OSD0']['lift_max']:.2f} | OSD {rec['osd0_ms_per_call']:.2f} ms/call", flush=True)
    return out

res = {"BB144_OSDsubset": run_subset(12, 6, "BB144", [0.03, 0.05], trials_per_sector=500, seed=999)}
json.dump(res, open(os.path.join(OUT, "results_osd_subset.json"), "w"), indent=2)
print("DONE osd subset")
