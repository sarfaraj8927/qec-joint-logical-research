"""Address: 'bursts come from unconverged attempts; fix those attempts and
most bursts should disappear.' Test on BB144 with stronger follow-ups
applied ONLY to BP-unconverged shots:
  - P0 GEfill (baseline Rule A)
  - P1 OSD0-selective (bitset reliability-ordered GE on unconverged shots)
  - P2 OSDlist-selective (order-1 style flip list, min-weight candidate)
Metrics overall and within the unconverged subset; rescue/break rates;
share of double-failure events originating from unconverged shots, before/after.
"""
import json, os, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(BASE, "osd_subset.py")).read().split("def run_subset")[0]
exec(src, globals())  # build_bb, Sector, bp_syndrome_batch (alpha=0.875), osd0_solve, dual_matrix

def stats(F):
    bursts = F.sum(axis=1)
    pj = F.mean(axis=0)
    joint = (F.T.astype(float) @ F) / max(F.shape[0], 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        lift = joint / np.outer(pj, pj)
    off = ~np.eye(F.shape[1], dtype=bool)
    lo = lift[off]; lo = lo[np.isfinite(lo)]
    return {"n": int(F.shape[0]), "block": float(np.mean(bursts > 0)),
            "Ewrong": float(bursts.mean()), "Pge2": float(np.mean(bursts >= 2)),
            "Ewrong_given_failed": float(bursts[bursts > 0].mean()) if np.any(bursts > 0) else None,
            "lift_mean": float(np.mean(lo)) if len(lo) else None}

HX, HZ = build_bb(12, 6)
n = HX.shape[1]
secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
rng = np.random.default_rng(31415)
results = {}

for p in [0.03, 0.05]:
    trials = 3000
    data = {k: [] for k in ["GE", "OSDsel", "OSDlist"]}
    conv_all = []
    rescue = {"OSDsel": [0, 0, 0], "OSDlist": [0, 0, 0]}  # [rescued, broken, unconverged_failed_GE]
    for (sector, Dmat) in [(secX, DX), (secZ, DZ)]:
        P = sector.P
        col_ints = []
        for j in range(n):
            v = 0
            for i in np.where(P[:, j])[0]:
                v |= (1 << int(i))
            col_ints.append(v)
        done = 0
        while done < trials:
            F = min(500, trials - done)
            e = (rng.random((F, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            conv = np.all((hard @ P.T) % 2 == syn, axis=1)
            conv_all.append(conv)
            estGE = sector.project_batch(syn, hard)
            true_lab = (e @ Dmat.T) % 2
            labGE = (estGE @ Dmat.T) % 2
            fGE = (labGE != true_lab).astype(np.int64)
            data["GE"].append(fGE)
            labOSD = labGE.copy(); labList = labGE.copy()
            for t in range(F):
                if conv[t]:
                    continue
                # OSD0 selective
                estO = osd0_solve(col_ints, P, syn[t], hard[t], tot[t], sector.rank)
                labO = (estO @ Dmat.T) % 2
                fO = (labO != true_lab[t]).astype(np.int64)
                labOSD[t] = labO
                ge_failed = bool(fGE[t].any()); o_failed = bool(fO.any())
                if ge_failed and not o_failed: rescue["OSDsel"][0] += 1
                if o_failed and not ge_failed: rescue["OSDsel"][1] += 1
                if ge_failed: rescue["OSDsel"][2] += 1
                # OSD-list selective: base + flips of 12 least reliable vars, projected, min weight
                order = np.argsort(np.abs(tot[t]))[:12]
                cand_hard = [hard[t]]
                for idx in order:
                    h2 = hard[t].copy(); h2[idx] ^= 1; cand_hard.append(h2)
                cand_hard = np.array(cand_hard)
                cand = sector.project_batch(np.repeat(syn[t:t+1], len(cand_hard), axis=0), cand_hard)
                wts = cand.sum(axis=1)
                best = cand[int(np.argmin(wts))]
                labL = (best @ Dmat.T) % 2
                fL = (labL != true_lab[t]).astype(np.int64)
                labList[t] = labL
                l_failed = bool(fL.any())
                if ge_failed and not l_failed: rescue["OSDlist"][0] += 1
                if l_failed and not ge_failed: rescue["OSDlist"][1] += 1
                if ge_failed: rescue["OSDlist"][2] += 1
            data["OSDsel"].append((labOSD != true_lab).astype(np.int64))
            data["OSDlist"].append((labList != true_lab).astype(np.int64))
            done += F
    conv = np.concatenate(conv_all)
    rec = {"p": p, "n_shots": int(conv.size), "frac_unconverged": float(np.mean(~conv)), "policies": {}}
    for k, v in data.items():
        Fm = np.vstack(v)
        rec["policies"][k] = {"overall": stats(Fm),
                              "unconverged_subset": stats(Fm[~conv]) if (~conv).sum() > 20 else None,
                              "converged_subset": stats(Fm[conv])}
        # share of doubles from unconverged-origin shots
        dbl = Fm.sum(axis=1) >= 2
        rec["policies"][k]["share_doubles_from_unconverged"] = float(np.mean(~conv[dbl])) if dbl.sum() else None
    rec["rescue"] = {k: {"rescued": v[0], "broken": v[1], "ge_failed_unconverged": v[2],
                         "rescue_rate": v[0] / max(v[2], 1)} for k, v in rescue.items()}
    results[f"p={p}"] = rec
    g = rec["policies"]["GE"]["overall"]; o = rec["policies"]["OSDsel"]["overall"]; l = rec["policies"]["OSDlist"]["overall"]
    print(f"p={p}: GE block={g['block']:.4f} Pge2={g['Pge2']:.4f} | OSDsel block={o['block']:.4f} Pge2={o['Pge2']:.4f} "
          f"share_dbl_unc GE={rec['policies']['GE']['share_doubles_from_unconverged']} -> OSD {rec['policies']['OSDsel']['share_doubles_from_unconverged']:.3f} | "
          f"OSDlist block={l['block']:.4f} Pge2={l['Pge2']:.4f} | rescue OSD {rec['rescue']['OSDsel']} list {rec['rescue']['OSDlist']}", flush=True)

json.dump(results, open(os.path.join(OUT, "results_burst_fix.json"), "w"), indent=2)
print("DONE burst fix experiment")
