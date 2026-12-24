"""Steps 1-3 for colleague independent research:
1) Canonical-ish logical basis: greedy stabiliser weight reduction of sector reps,
   rerun BB144 headline per-logical statistics in reduced basis (compare original).
2) True per-logical selective solver: restricted GE/OSD on variables supporting
   uncertain logicals + unsatisfied checks only (fallback to GE fill counted).
3) Rule C v2: OSD-list joint aggregation (flip candidates projected via RREF),
   multi-p validation with paired McNemar tests vs Rule A.
"""
import json, os, time, itertools
import numpy as np
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(BASE, "osd_subset.py")).read().split("def run_subset")[0]
exec(src, globals())  # gives build_bb, Sector, bp_syndrome_batch (alpha=0.875), osd0_solve, dual_matrix

def dual_from_reduced(sec, other, sec_red, other_red):
    A = (sec_red @ other_red.T) % 2
    ATinv = gf2_inv(A.T)
    assert ATinv is not None, "pairing not invertible"
    D = (ATinv @ other_red) % 2
    assert np.array_equal((sec_red @ D.T) % 2, np.eye(len(sec_red), dtype=np.int64))
    return D

def reduce_reps(reps, stab):
    out = []
    passes_used = []
    for v0 in reps:
        v = v0.copy()
        for ps in range(30):
            improved = False
            for s in stab:
                cand = v ^ s
                if cand.sum() < v.sum():
                    v = cand; improved = True
            if not improved:
                passes_used.append(ps+1); break
        out.append(v)
    return np.array(out), passes_used

def lift_stats(F):
    pj = F.mean(axis=0)
    joint = (F.T.astype(float) @ F) / F.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        lift = joint / np.outer(pj, pj)
    off = ~np.eye(F.shape[1], dtype=bool)
    lo = lift[off]; lo = lo[np.isfinite(lo)]
    bursts = F.sum(axis=1)
    return {"mean_lift": float(np.mean(lo)), "max_lift": float(np.max(lo)),
            "Pge2": float(np.mean(bursts >= 2)), "Ewrong": float(bursts.mean()),
            "block": float(np.mean(bursts > 0)),
            "per_logical": [float(x) for x in pj]}

HX, HZ = build_bb(12, 6)
n = HX.shape[1]
secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
print(f"original rep weights X: {secX.reps.sum(axis=1).tolist()}")
print(f"original rep weights Z: {secZ.reps.sum(axis=1).tolist()}")
redX, px = reduce_reps(secX.reps, HX)
redZ, pz = reduce_reps(secZ.reps, HZ)
print(f"reduced rep weights X: {redX.sum(axis=1).tolist()} passes={px}")
print(f"reduced rep weights Z: {redZ.sum(axis=1).tolist()} passes={pz}")
DXr = dual_from_reduced(secX, secZ, redX, redZ)
DZr = dual_from_reduced(secZ, secX, redZ, redX)
supDXr = [np.where(DXr[j])[0] for j in range(12)]
supDZr = [np.where(DZr[j])[0] for j in range(12)]
print(f"reduced dual support sizes X: {[len(s) for s in supDXr]}")
print(f"reduced dual support sizes Z: {[len(s) for s in supDZr]}")

results = {"step1_weights": {"origX": secX.reps.sum(axis=1).astype(int).tolist(),
                             "redX": redX.sum(axis=1).astype(int).tolist(),
                             "origZ": secZ.reps.sum(axis=1).astype(int).tolist(),
                             "redZ": redZ.sum(axis=1).astype(int).tolist()},
           "step1_headlines": {}, "step2_selective": {}, "step3_ruleC": {}}
np.savez(os.path.join(OUT, "reduced_reps_BB144.npz"), redX=redX, redZ=redZ, DX=DXr, DZ=DZr)

t0 = time.time()
# ---------- Step 1: headline rerun in reduced basis (same seed/protocol as decomposition) ----------
rng = np.random.default_rng(20261224)
for p in [0.03, 0.05]:
    FA = []
    for (sector, Dmat) in [(secX, DXr), (secZ, DZr)]:
        P = sector.P; done = 0
        while done < 2500:
            F = min(500, 2500-done)
            e = (rng.random((F, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            estA = sector.project_batch(syn, hard)
            FA.append((((estA @ Dmat.T) % 2) != ((e @ Dmat.T) % 2)).astype(np.int64))
            done += F
    FA = np.vstack(FA)
    st = lift_stats(FA)
    results["step1_headlines"][f"p={p}"] = st
    print(f"[Step1 reduced basis] BB144 p={p}: block={st['block']:.4f} Ewrong={st['Ewrong']:.3f} "
          f"liftmean={st['mean_lift']:.2f} liftmax={st['max_lift']:.1f} Pge2={st['Pge2']:.4f} "
          f"(orig basis: block~0.0142/0.0984 Ewrong 0.067/0.499 liftmean 78.6/10.9)", flush=True)

# ---------- Step 2: true per-logical selective solver ----------
def solve_restricted(Psub, rhs, tot_sub):
    """Solve Psub delta = rhs with free vars delta=0, pivots = least reliable indep cols.
    Returns delta or None."""
    ms, ns = Psub.shape
    rank_sub = gf2_rank(Psub)
    col_ints = []
    for j in range(ns):
        v = 0
        for i in np.where(Psub[:, j])[0]:
            v |= (1 << int(i))
        col_ints.append(v)
    return osd0_solve(col_ints, Psub, rhs, np.zeros(ns, dtype=np.int64), tot_sub, rank_sub)

rng = np.random.default_rng(555)
for p in [0.03, 0.05, 0.07]:
    polls = {k: [] for k in ["GE", "OSDall", "SelShot", "SelLogical"]}
    esc_shots = 0; tot_shots = 0; fallbacks = 0; C_sizes = []; R_sizes = []; calls = 0
    for (sector, Dmat, sups_dual, reps_red) in [(secX, DXr, supDXr, redX), (secZ, DZr, supDZr, redZ)]:
        P = sector.P
        col_ints_global = []
        for j in range(n):
            v = 0
            for i in np.where(P[:, j])[0]:
                v |= (1 << int(i))
            col_ints_global.append(v)
        done = 0
        while done < 800:
            F = min(400, 800-done)
            e = (rng.random((F, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            conv = np.all((hard @ P.T) % 2 == syn, axis=1)
            estGE = sector.project_batch(syn, hard)
            true_lab = (e @ Dmat.T) % 2
            labGE = (estGE @ Dmat.T) % 2
            q = 1.0 / (1.0 + np.exp(np.clip(tot, -30, 30)))
            tvals = 1 - 2 * q
            probsB = np.zeros((F, 12))
            for j in range(12):
                probsB[:, j] = (1 - np.prod(tvals[:, sups_dual[j]], axis=1)) / 2
            labOSD = np.zeros_like(labGE); labSelShot = labGE.copy(); labSelLog = labGE.copy()
            for t in range(F):
                estO = osd0_solve(col_ints_global, P, syn[t], hard[t], tot[t], sector.rank)
                calls += 1
                labOSD[t] = (estO @ Dmat.T) % 2
                if not conv[t]:
                    labSelShot[t] = labOSD[t]; esc_shots += 1
                # per-logical restricted solver
                unc = np.where((probsB[t] > 0.1) & (probsB[t] < 0.9))[0]
                rvec = (syn[t] ^ ((P @ hard[t]) % 2))
                unsat = np.where(rvec == 1)[0]
                if len(unc) == 0 and len(unsat) == 0:
                    labSelLog[t] = labGE[t]
                else:
                    Cset = set()
                    for j in unc:
                        Cset.update(np.where(reps_red[j])[0].tolist())
                    for a in unsat:
                        Cset.update(np.where(P[a])[0].tolist())
                    C = np.array(sorted(Cset), dtype=int)
                    rows_sub = np.where(P[:, C].sum(axis=1) > 0)[0]
                    C_sizes.append(len(C)); R_sizes.append(len(rows_sub))
                    Psub = P[np.ix_(rows_sub, C)]
                    rhs = rvec[rows_sub]
                    delta = solve_restricted(Psub, rhs, tot[t][C])
                    if delta is None or not np.array_equal((Psub @ delta) % 2, rhs):
                        fallbacks += 1
                        labSelLog[t] = labGE[t]  # fallback to GE fill
                    else:
                        est = hard[t].copy(); est[C] ^= delta
                        # rows outside subproblem must also be satisfied; if not, fallback
                        if np.all((P @ est) % 2 == syn[t]):
                            labSelLog[t] = (est @ Dmat.T) % 2
                        else:
                            fallbacks += 1; labSelLog[t] = labGE[t]
                tot_shots += 1
            polls["GE"].append((labGE != true_lab).astype(np.int64))
            polls["OSDall"].append((labOSD != true_lab).astype(np.int64))
            polls["SelShot"].append((labSelShot != true_lab).astype(np.int64))
            polls["SelLogical"].append((labSelLog != true_lab).astype(np.int64))
            done += F
    rec = {}
    for k, v in polls.items():
        Fm = np.vstack(v); bursts = Fm.sum(axis=1)
        rec[k] = {"block": float(np.mean(bursts > 0)), "Ewrong": float(bursts.mean()), "Pge2": float(np.mean(bursts >= 2))}
    rec.update({"esc_shot_frac": esc_shots / tot_shots,
                "mean_cluster_vars": float(np.mean(C_sizes)) if C_sizes else 0.0,
                "mean_cluster_rows": float(np.mean(R_sizes)) if R_sizes else 0.0,
                "fallback_rate_of_calls": fallbacks / max(calls, 1),
                "n_shots": int(tot_shots)})
    results["step2_selective"][f"p={p}"] = rec
    print(f"[Step2] p={p}: GE {rec['GE']['block']:.4f}/{rec['GE']['Ewrong']:.3f} OSDall {rec['OSDall']['block']:.4f}/{rec['OSDall']['Ewrong']:.3f} "
          f"SelShot {rec['SelShot']['block']:.4f}/{rec['SelShot']['Ewrong']:.3f} (esc {rec['esc_shot_frac']:.3f}) "
          f"SelLogical {rec['SelLogical']['block']:.4f}/{rec['SelLogical']['Ewrong']:.3f} "
          f"(meanC={rec['mean_cluster_vars']:.1f}vars/{rec['mean_cluster_rows']:.1f}rows fallback={rec['fallback_rate_of_calls']:.3f})", flush=True)

# ---------- Step 3: Rule C v2 OSD-list aggregation, multi-p ----------
rng = np.random.default_rng(7771)
Lflips = 10
for p in [0.03, 0.05, 0.07]:
    outcomes = {"A": [], "B": [], "Cjoint": [], "Cmarg": []}  # per-shot failure bits (12,)
    for (sector, Dmat, sups_dual) in [(secX, DXr, supDXr), (secZ, DZr, supDZr)]:
        P = sector.P
        trialsC = 300
        done = 0
        while done < trialsC:
            F = min(150, trialsC - done)
            e = (rng.random((F, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            estGE = sector.project_batch(syn, hard)
            true_lab = (e @ Dmat.T) % 2
            labA = (estGE @ Dmat.T) % 2
            q = 1.0 / (1.0 + np.exp(np.clip(tot, -30, 30)))
            tvals = 1 - 2 * q
            probsB = np.zeros((F, 12))
            for j in range(12):
                probsB[:, j] = (1 - np.prod(tvals[:, sups_dual[j]], axis=1)) / 2
            labB = (probsB > 0.5).astype(np.int64)
            # candidate list per shot: base + single flips of Lflips least reliable vars
            # + pair flips among 5 least reliable (projected via RREF batch per shot)
            labCj = np.zeros_like(labA); labCm = np.zeros_like(labA)
            for t in range(F):
                order = np.argsort(np.abs(tot[t]))
                cand_hard = [hard[t]]
                for idx in order[:Lflips]:
                    h2 = hard[t].copy(); h2[idx] ^= 1; cand_hard.append(h2)
                for a, b in itertools.combinations(order[:5].tolist(), 2):
                    h2 = hard[t].copy(); h2[a] ^= 1; h2[b] ^= 1; cand_hard.append(h2)
                cand_hard = np.array(cand_hard)
                syn_rep = np.repeat(syn[t:t+1], len(cand_hard), axis=0)
                cand = sector.project_batch(syn_rep, cand_hard)
                labs = (cand @ Dmat.T) % 2
                logw = cand.sum(axis=1) * np.log(p / (1 - p))
                wts = np.exp(logw - logw.max())
                groups = {}
                for si in range(len(cand)):
                    key = tuple(labs[si].tolist())
                    groups[key] = groups.get(key, 0.0) + float(wts[si])
                labCj[t] = np.array(max(groups, key=groups.get), dtype=np.int64)
                marg = np.zeros(12)
                for key, w in groups.items():
                    marg += w * np.array(key)
                labCm[t] = (marg > 0.5 * sum(groups.values())).astype(np.int64)
            outcomes["A"].append((labA != true_lab).astype(np.int64))
            outcomes["B"].append((labB != true_lab).astype(np.int64))
            outcomes["Cjoint"].append((labCj != true_lab).astype(np.int64))
            outcomes["Cmarg"].append((labCm != true_lab).astype(np.int64))
            done += F
    rec = {}
    Fm = {k: np.vstack(v) for k, v in outcomes.items()}
    for k, arr in Fm.items():
        bursts = arr.sum(axis=1)
        rec[k] = {"block": float(np.mean(bursts > 0)), "Ewrong": float(bursts.mean())}
    # McNemar (exact binomial) A vs Cjoint on block success
    a_fail = Fm["A"].any(axis=1); c_fail = Fm["Cjoint"].any(axis=1)
    b_only = int(np.sum(a_fail & ~c_fail)); c_only = int(np.sum(~a_fail & c_fail))
    if b_only + c_only > 0:
        mc_p = float(stats.binomtest(min(b_only, c_only), b_only + c_only, 0.5).pvalue)
    else:
        mc_p = 1.0
    rec["mcnemar_A_vs_Cjoint"] = {"A_fail_C_ok": b_only, "A_ok_C_fail": c_only, "p_value": mc_p}
    rec["n_shots"] = int(Fm["A"].shape[0]); rec["p"] = p
    results["step3_ruleC"][f"p={p}"] = rec
    print(f"[Step3 RuleC v2] p={p}: A {rec['A']['block']:.4f}/{rec['A']['Ewrong']:.3f} B {rec['B']['block']:.4f}/{rec['B']['Ewrong']:.3f} "
          f"Cjoint {rec['Cjoint']['block']:.4f}/{rec['Cjoint']['Ewrong']:.3f} Cmarg {rec['Cmarg']['block']:.4f}/{rec['Cmarg']['Ewrong']:.3f} "
          f"McNemar b={b_only} c={c_only} p={mc_p:.3g}", flush=True)

results["seconds_total"] = round(time.time() - t0, 1)
json.dump(results, open(os.path.join(OUT, "results_steps123.json"), "w"), indent=2)
print("DONE steps123 in", results["seconds_total"], "s")
