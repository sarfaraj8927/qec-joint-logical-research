"""Independent next step for colleague direction:
Selective OSD escalation policies on BB144 (alpha=0.875 BP).
P0: BP+GEfill for all shots (Rule A baseline)
P1: BP+OSD0 for all shots (always escalate)
P2: selective-shot: converged -> BP hard label; unconverged -> OSD0 label
P3: selective-logical hybrid: GE label, but replace bits where Rule-B posterior
    is uncertain (0.1<p<0.9) with OSD0 label bits.
Metrics: block failure, E[#wrong], burst P>=2, escalation fractions.
"""
import json, os, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
# import utilities + osd0_solve from osd_subset (up to its run_subset definition)
src = open(os.path.join(BASE, "osd_subset.py")).read().split("def run_subset")[0]
exec(src, globals())

rng = np.random.default_rng(555)
HX, HZ = build_bb(12, 6)
n = HX.shape[1]
secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
supX = [np.where(DX[j])[0] for j in range(12)]
supZ = [np.where(DZ[j])[0] for j in range(12)]

def metrics(F):
    bursts = F.sum(axis=1)
    return {"block": float(np.mean(bursts > 0)), "Ewrong": float(bursts.mean()),
            "Pge2": float(np.mean(bursts >= 2)), "n": int(F.shape[0])}

results = {}
for p in [0.03, 0.05, 0.07]:
    F = {k: [] for k in ["P0_GE", "P1_OSDall", "P2_selshot", "P3_sellogical"]}
    esc_shots = esc_bits = tot_bits = 0
    t_osd = 0.0; n_osd = 0
    for (sector, Dmat, sups) in [(secX, DX, supX), (secZ, DZ, supZ)]:
        P = sector.P
        col_ints = []
        for j in range(n):
            v = 0
            for i in np.where(P[:, j])[0]:
                v |= (1 << int(i))
            col_ints.append(v)
        trials = 800
        done = 0
        while done < trials:
            Fn = min(400, trials - done)
            e = (rng.random((Fn, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            conv = np.all((hard @ P.T) % 2 == syn, axis=1)
            estGE = sector.project_batch(syn, hard)
            true_lab = (e @ Dmat.T) % 2
            labGE = (estGE @ Dmat.T) % 2
            q = 1.0 / (1.0 + np.exp(np.clip(tot, -30, 30)))
            tvals = 1 - 2 * q
            probsB = np.zeros((Fn, 12))
            for j in range(12):
                probsB[:, j] = (1 - np.prod(tvals[:, sups[j]], axis=1)) / 2
            F["P0_GE"].append((labGE != true_lab).astype(np.int64))
            labOSD = np.zeros_like(labGE)
            labSelShot = labGE.copy()
            for t in range(Fn):
                t0 = time.perf_counter()
                est = osd0_solve(col_ints, P, syn[t], hard[t], tot[t], sector.rank)
                t_osd += time.perf_counter() - t0; n_osd += 1
                labOSD[t] = (est @ Dmat.T) % 2
                if not conv[t]:
                    labSelShot[t] = labOSD[t]
                    esc_shots += 1
            F["P1_OSDall"].append((labOSD != true_lab).astype(np.int64))
            F["P2_selshot"].append((labSelShot != true_lab).astype(np.int64))
            # P3 hybrid logical
            labH = labGE.copy()
            uncertain = (probsB > 0.1) & (probsB < 0.9)
            labH = np.where(uncertain, labOSD, labGE)
            esc_bits += int(uncertain.sum()); tot_bits += uncertain.size
            F["P3_sellogical"].append((labH != true_lab).astype(np.int64))
            done += Fn
    rec = {k: metrics(np.vstack(v)) for k, v in F.items()}
    rec["esc_shot_frac"] = esc_shots / (2 * 800)
    rec["esc_logical_frac"] = esc_bits / tot_bits
    rec["osd_ms_per_call"] = (t_osd / max(n_osd, 1)) * 1000
    rec["p"] = p
    results[f"BB144_p{p}"] = rec
    print(f"p={p}: P0 block={rec['P0_GE']['block']:.4f} Ew={rec['P0_GE']['Ewrong']:.3f} Pge2={rec['P0_GE']['Pge2']:.4f} | "
          f"P1(OSDall) block={rec['P1_OSDall']['block']:.4f} Ew={rec['P1_OSDall']['Ewrong']:.3f} | "
          f"P2(selshot, esc={rec['esc_shot_frac']:.3f}) block={rec['P2_selshot']['block']:.4f} Ew={rec['P2_selshot']['Ewrong']:.3f} Pge2={rec['P2_selshot']['Pge2']:.4f} | "
          f"P3(sellogical, escbits={rec['esc_logical_frac']:.3f}) block={rec['P3_sellogical']['block']:.4f} Ew={rec['P3_sellogical']['Ewrong']:.3f}", flush=True)

json.dump(results, open(os.path.join(OUT, "results_selective.json"), "w"), indent=2)
print("DONE selective routing")
