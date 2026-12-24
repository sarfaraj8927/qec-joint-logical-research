"""Sarfaraj thesis core experiment (independent run):
Localized clustering post-processing vs global GE-fill / OSD-0 on BB144,
phenomenological per-sector bit-flip noise, normalised Min-Sum BP (alpha=0.875).
Cluster: correction supported on variables within Tanner distance R of
unsatisfied checks; restricted reliability-ordered GE solve on the induced
subproblem; fallback to global GE fill counted separately.
Policies: BPonly(hard), BP+GE, BP+OSD0, BP+ClusterR1, BP+ClusterR2.
Metrics: block failure (any logical), E[wrong logicals], cluster size,
fallback rate, solver ms/call (bitset GE, Python timing caveat in report).
"""
import json, os, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(BASE, "osd_subset.py")).read().split("def run_subset")[0]
exec(src, globals())  # build_bb, Sector, bp_syndrome_batch(alpha=.875), osd0_solve, dual_matrix

def solve_restricted(Psub, rhs, tot_sub):
    ms, ns = Psub.shape
    if ns == 0:
        return np.zeros(0, dtype=np.int64) if np.all(rhs == 0) else None
    rank_sub = gf2_rank(Psub)
    col_ints = []
    for j in range(ns):
        v = 0
        for i in np.where(Psub[:, j])[0]:
            v |= (1 << int(i))
        col_ints.append(v)
    return osd0_solve(col_ints, Psub, rhs, np.zeros(ns, dtype=np.int64), tot_sub, rank_sub)

HX, HZ = build_bb(12, 6)
n = HX.shape[1]
secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
rng = np.random.default_rng(2027)

results = {}
for p in [0.03, 0.05, 0.07]:
    F = {k: [] for k in ["BPonly", "GE", "OSD0", "ClustR1", "ClustR2"]}
    stats = {k: {"Cvars": [], "fallbacks": 0, "calls": 0, "ms_total": 0.0} for k in ["OSD0", "ClustR1", "ClustR2"]}
    for (sector, Dmat) in [(secX, DX), (secZ, DZ)]:
        P = sector.P
        col_ints_global = []
        for j in range(n):
            v = 0
            for i in np.where(P[:, j])[0]:
                v |= (1 << int(i))
            col_ints_global.append(v)
        # Tanner adjacency for cluster expansion
        var_checks = [np.where(P[:, j])[0] for j in range(n)]
        chk_vars = [np.where(P[i, :])[0] for i in range(P.shape[0])]
        trials = 800; done = 0
        while done < trials:
            Fn = min(400, trials - done)
            e = (rng.random((Fn, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            estGE = sector.project_batch(syn, hard)
            true_lab = (e @ Dmat.T) % 2
            F["BPonly"].append((((hard @ Dmat.T) % 2) != true_lab).astype(np.int64))
            F["GE"].append((((estGE @ Dmat.T) % 2) != true_lab).astype(np.int64))
            for t in range(Fn):
                # OSD0 global
                t0 = time.perf_counter()
                estO = osd0_solve(col_ints_global, P, syn[t], hard[t], tot[t], sector.rank)
                stats["OSD0"]["ms_total"] += (time.perf_counter() - t0) * 1000; stats["OSD0"]["calls"] += 1
                F["OSD0"].append((((estO @ Dmat.T) % 2) != true_lab[t]).astype(np.int64)[None, :])
                # clusters
                rvec = (syn[t] ^ ((P @ hard[t]) % 2))
                unsat = np.where(rvec == 1)[0]
                for rname, R in [("ClustR1", 1), ("ClustR2", 2)]:
                    if len(unsat) == 0:
                        estC = hard[t]
                    else:
                        Cset = set()
                        for a in unsat:
                            Cset.update(chk_vars[a].tolist())
                        if R == 2:
                            extra = set()
                            for j in list(Cset):
                                for a in var_checks[j]:
                                    extra.update(chk_vars[a].tolist())
                            Cset |= extra
                        C = np.array(sorted(Cset), dtype=int)
                        rows_sub = np.where(P[:, C].sum(axis=1) > 0)[0]
                        stats[rname]["Cvars"].append(len(C)); stats[rname]["calls"] += 1
                        Psub = P[np.ix_(rows_sub, C)]
                        rhs = rvec[rows_sub]
                        t0 = time.perf_counter()
                        delta = solve_restricted(Psub, rhs, tot[t][C])
                        stats[rname]["ms_total"] += (time.perf_counter() - t0) * 1000
                        if delta is None or not np.array_equal((Psub @ delta) % 2, rhs):
                            stats[rname]["fallbacks"] += 1
                            estC = estGE[t]
                        else:
                            estC = hard[t].copy(); estC[C] ^= delta
                            if not np.all((P @ estC) % 2 == syn[t]):
                                stats[rname]["fallbacks"] += 1; estC = estGE[t]
                    F[rname].append((((estC @ Dmat.T) % 2) != true_lab[t]).astype(np.int64)[None, :])
            done += Fn
    rec = {}
    for k, v in F.items():
        Fm = np.vstack(v); bursts = Fm.sum(axis=1)
        rec[k] = {"block": float(np.mean(bursts > 0)), "Ewrong": float(bursts.mean())}
    for k in ["OSD0", "ClustR1", "ClustR2"]:
        st = stats[k]
        rec[k + "_meta"] = {"mean_ms_per_call": st["ms_total"] / max(st["calls"], 1),
                            "mean_cluster_vars": float(np.mean(st["Cvars"])) if st["Cvars"] else 0.0,
                            "fallback_rate": st["fallbacks"] / max(st["calls"], 1)}
    rec["p"] = p
    results[f"p={p}"] = rec
    print(f"p={p}: BPonly {rec['BPonly']['block']:.4f}/{rec['BPonly']['Ewrong']:.3f} GE {rec['GE']['block']:.4f}/{rec['GE']['Ewrong']:.3f} "
          f"OSD0 {rec['OSD0']['block']:.4f}/{rec['OSD0']['Ewrong']:.3f} ({rec['OSD0_meta']['mean_ms_per_call']:.2f}ms) "
          f"R1 {rec['ClustR1']['block']:.4f}/{rec['ClustR1']['Ewrong']:.3f} (C={rec['ClustR1_meta']['mean_cluster_vars']:.0f}vars fb={rec['ClustR1_meta']['fallback_rate']:.3f} {rec['ClustR1_meta']['mean_ms_per_call']:.2f}ms) "
          f"R2 {rec['ClustR2']['block']:.4f}/{rec['ClustR2']['Ewrong']:.3f} (C={rec['ClustR2_meta']['mean_cluster_vars']:.0f}vars fb={rec['ClustR2_meta']['fallback_rate']:.3f} {rec['ClustR2_meta']['mean_ms_per_call']:.2f}ms)", flush=True)

json.dump(results, open(os.path.join(OUT, "results_clustering.json"), "w"), indent=2)
print("DONE clustering experiment")
