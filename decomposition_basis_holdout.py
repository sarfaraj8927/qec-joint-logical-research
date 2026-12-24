"""Roadmap steps for colleague research:
(1) converged-vs-unconverged decomposition of logical-failure bursts,
(2) logical-basis sensitivity via random GL(12,2) relabelling,
(3) held-out seed replication (seed 777) of headline BB144 numbers.
Reuses utilities from bb_joint_research.py (alpha=0.875 normalised Min-Sum).
"""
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

def lift_stats(F):
    """F: (T,12) failure bits. Returns mean/max off-diag lift, burst dist."""
    pj = F.mean(axis=0)
    joint = (F.T.astype(float) @ F) / F.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        lift = joint / np.outer(pj, pj)
    off = ~np.eye(F.shape[1], dtype=bool)
    lo = lift[off]; lo = lo[np.isfinite(lo)]
    bursts = F.sum(axis=1)
    return {"mean_lift": float(np.mean(lo)) if len(lo) else None,
            "max_lift": float(np.max(lo)) if len(lo) else None,
            "P0": float(np.mean(bursts == 0)), "Pge2": float(np.mean(bursts >= 2)),
            "Ewrong": float(bursts.mean()),
            "Ewrong_given_failed": float(bursts[bursts > 0].mean()) if np.any(bursts > 0) else None,
            "n_failed": int(np.sum(bursts > 0)), "n_doubleplus": int(np.sum(bursts >= 2))}

def collect(l, m, p, trials_per_sector, seed):
    global rng
    rng = np.random.default_rng(seed)
    HX, HZ = build_bb(l, m)
    n = HX.shape[1]
    secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
    DX = dual_matrix(secX, secZ); DZ = dual_matrix(secZ, secX)
    supX = [np.where(DX[j])[0] for j in range(12)]
    supZ = [np.where(DZ[j])[0] for j in range(12)]
    F_A = []; F_B = []; conv_all = []
    for (sector, Dmat, sups) in [(secX, DX, supX), (secZ, DZ, supZ)]:
        P = sector.P
        done = 0
        while done < trials_per_sector:
            F = min(500, trials_per_sector - done)
            e = (rng.random((F, n)) < p).astype(np.int64)
            syn = (e @ P.T) % 2
            hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
            conv = np.all((hard @ P.T) % 2 == syn, axis=1)
            estA = sector.project_batch(syn, hard)
            true_lab = (e @ Dmat.T) % 2
            labA = (estA @ Dmat.T) % 2
            q = 1.0 / (1.0 + np.exp(np.clip(tot, -30, 30)))
            tvals = 1 - 2 * q
            probsB = np.zeros((F, 12))
            for j in range(12):
                probsB[:, j] = (1 - np.prod(tvals[:, sups[j]], axis=1)) / 2
            labB = (probsB > 0.5).astype(np.int64)
            F_A.append((labA != true_lab).astype(np.int64))
            F_B.append((labB != true_lab).astype(np.int64))
            conv_all.append(conv)
            done += F
    return np.vstack(F_A), np.vstack(F_B), np.concatenate(conv_all)

def random_gl12(seed=31337):
    r = np.random.default_rng(seed)
    while True:
        M = r.integers(0, 2, size=(12, 12))
        if gf2_rank(M) == 12:
            return M

results = {"decomposition": {}, "basis_sensitivity": {}, "holdout_seed777": {}}
t0 = time.time()

# (1)+(2) BB144 and BB72 at p=0.03, 0.05
for (l, m, label) in [(12, 6, "BB144"), (6, 6, "BB72")]:
    for p in [0.03, 0.05]:
        FA, FB, conv = collect(l, m, p, trials_per_sector=2500, seed=20261224)
        key = f"{label}_p{p}"
        overall = lift_stats(FA)
        conv_stats = lift_stats(FA[conv]) if conv.sum() > 50 else None
        unc_stats = lift_stats(FA[~conv]) if (~conv).sum() > 50 else None
        # share of double+ events from unconverged shots
        bursts = FA.sum(axis=1)
        dbl = bursts >= 2
        share_dbl_unc = float(np.mean(~conv[dbl])) if dbl.sum() else None
        failed = bursts > 0
        share_fail_unc = float(np.mean(~conv[failed])) if failed.sum() else None
        rec = {"n_shots": int(FA.shape[0]), "frac_unconverged": float(np.mean(~conv)),
               "overall": overall, "converged_only": conv_stats, "unconverged_only": unc_stats,
               "share_doubleplus_from_unconverged": share_dbl_unc,
               "share_failed_from_unconverged": share_fail_unc,
               "block_A": float(np.mean(failed)), "Ewrong_A": float(FA.sum(axis=1).mean()),
               "Ewrong_B": float(FB.sum(axis=1).mean()),
               "block_B": float(np.mean(FB.any(axis=1)))}
        results["decomposition"][key] = rec
        # (2) basis sensitivity: random GL(12) mixing of logical labels
        M = random_gl12()
        FA_mixed = (FA @ M.T) % 2
        mixed = lift_stats(FA_mixed)
        # block failure must be invariant (any nonzero -> nonzero under invertible M)
        assert abs(np.mean(FA_mixed.any(axis=1)) - np.mean(failed)) < 1e-12
        results["basis_sensitivity"][key] = {
            "orig_mean_lift": overall["mean_lift"], "orig_max_lift": overall["max_lift"],
            "orig_Pge2": overall["Pge2"], "orig_Ewrong": overall["Ewrong"],
            "mixed_mean_lift": mixed["mean_lift"], "mixed_max_lift": mixed["max_lift"],
            "mixed_Pge2": mixed["Pge2"], "mixed_Ewrong": mixed["Ewrong"],
            "block_invariant_check": True}
        print(f"[{key}] unconverged={np.mean(~conv):.3f} blockA={rec['block_A']:.4f} "
              f"EwrongA={overall['Ewrong']:.3f} (failed-conv Ewrong={conv_stats['Ewrong_given_failed'] if conv_stats else None}, "
              f"failed-unc Ewrong={unc_stats['Ewrong_given_failed'] if unc_stats else None}) "
              f"share_dbl_from_unc={share_dbl_unc} | basis-mixed liftmean {overall['mean_lift']:.2f}->{mixed['mean_lift']:.2f} "
              f"Pge2 {overall['Pge2']:.4f}->{mixed['Pge2']:.4f} Ewrong {overall['Ewrong']:.3f}->{mixed['Ewrong']:.3f} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

# (3) holdout seed 777, BB144 p=0.05 (compare main seed 20261224 p=0.05: blockA .0995 EwrongA .489)
FA, FB, conv = collect(12, 6, 0.05, trials_per_sector=3000, seed=777)
st = lift_stats(FA)
results["holdout_seed777"]["BB144_p0.05"] = {
    "block_A": float(np.mean(FA.any(axis=1))), "Ewrong_A": float(FA.sum(axis=1).mean()),
    "block_B": float(np.mean(FB.any(axis=1))), "Ewrong_B": float(FB.sum(axis=1).mean()),
    "lift_mean": st["mean_lift"], "lift_max": st["max_lift"], "Pge2": st["Pge2"],
    "frac_unconverged": float(np.mean(~conv))}
print("holdout:", results["holdout_seed777"], flush=True)

json.dump(results, open(os.path.join(OUT, "results_decomposition.json"), "w"), indent=2)
print("DONE decomposition/basis/holdout in", round(time.time()-t0, 1), "s")
