"""Hardcore research for colleague direction:
BB codes [[72,12,6]] / [[144,12,12]] (Bravyi et al. polynomials A=x^3+y+y^2, B=y^3+x+x^2),
phenomenological per-sector bit-flip noise, batched syndrome BP (Min-Sum),
projected GE candidate (Rule A) vs per-logical marginal (Rule B, BP-LLR dual-support)
vs joint coset list MAP (Rule C, sampled candidates, subset).
Outputs: inter-logical failure correlations (lift/MI/burst), A/B/C comparison,
calibration of per-logical posteriors, figures + results.json.
"""
import json, os, time, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results_joint")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261224)

def gf2_rref_transform(P):
    """Return R, E, pivots with R = E*P (mod 2), R in reduced row echelon form."""
    P = (P.copy() & 1).astype(np.int64)
    m, n = P.shape
    Aug = np.hstack([P, np.eye(m, dtype=np.int64)])
    pivots = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if Aug[i, c]:
                piv = i; break
        if piv is None:
            continue
        Aug[[r, piv]] = Aug[[piv, r]]
        for i in range(m):
            if i != r and Aug[i, c]:
                Aug[i] ^= Aug[r]
        pivots.append(c); r += 1
        if r == m:
            break
    return Aug[:, :n], Aug[:, n:], pivots

def gf2_rank(A):
    _, _, piv = gf2_rref_transform(A)
    return len(piv)

def gf2_inv(M):
    M = (M.copy() & 1).astype(np.int64)
    n = M.shape[0]
    Aug = np.hstack([M, np.eye(n, dtype=np.int64)])
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, n):
            if Aug[i, c]:
                piv = i; break
        if piv is None:
            return None
        Aug[[r, piv]] = Aug[[piv, r]]
        for i in range(n):
            if i != r and Aug[i, c]:
                Aug[i] ^= Aug[r]
        r += 1
    return Aug[:, n:]

def nullspace_basis(P):
    """Basis (rows) of {x : P x = 0} over GF(2)."""
    R, _, pivots = gf2_rref_transform(P)
    n = P.shape[1]
    piv_set = set(pivots)
    free = [c for c in range(n) if c not in piv_set]
    basis = []
    for f in free:
        v = np.zeros(n, dtype=np.int64); v[f] = 1
        for row, pc in enumerate(pivots):
            v[pc] = R[row, f]
        basis.append(v)
    return np.array(basis, dtype=np.int64), pivots, free

def vec_to_int(v):
    x = 0
    for j, b in enumerate(v):
        if b: x |= (1 << j)
    return x

def int_to_vec(x, n):
    return np.array([(x >> j) & 1 for j in range(n)], dtype=np.int64)

class Echelon:
    """Row-echelon basis over GF(2) using Python ints (highest-bit pivots)."""
    def __init__(self):
        self.basis = {}  # pivot bit -> vector int
    def reduce(self, x):
        while x:
            p = x.bit_length() - 1
            if p not in self.basis:
                break
            x ^= self.basis[p]
        return x
    def add(self, x):
        x = self.reduce(x)
        if x:
            self.basis[x.bit_length() - 1] = x
            return True
        return False
    def contains(self, x):
        return self.reduce(x) == 0

def independent_rows(M):
    """Greedy independent row subset of M (as int vectors), returns list of ints."""
    ech = Echelon(); kept = []
    for row in M:
        x = vec_to_int(row)
        if ech.add(x):
            kept.append(x)
    return kept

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

Aterms = [(3, 0), (0, 1), (0, 2)]   # A = x^3 + y + y^2
Bterms = [(0, 3), (1, 0), (2, 0)]   # B = y^3 + x + x^2

def build_bb(l, m):
    A = poly_mat(Aterms, l, m); B = poly_mat(Bterms, l, m)
    HX = np.hstack([A, B]) % 2
    HZ = np.hstack([B.T, A.T]) % 2
    return HX, HZ

class Sector:
    """One CSS sector: errors detected by P, stabiliser-equivalent rows from Other."""
    def __init__(self, P, Other, name):
        self.P = P; self.Other = Other; self.name = name
        self.n = P.shape[1]
        self.R, self.E, self.pivots = gf2_rref_transform(P)
        self.rank = len(self.pivots)
        piv_set = set(self.pivots)
        self.free = [c for c in range(self.n) if c not in piv_set]
        # stabiliser row basis (independent rows of Other)
        self.stab_rows_int = independent_rows(Other)
        # logical reps: ker(P) basis modulo rowspan(Other)
        ker_basis, _, _ = nullspace_basis(P)
        ech = Echelon()
        for x in self.stab_rows_int:
            ech.add(x)
        self.reps = []
        for v in ker_basis:
            x = vec_to_int(v)
            if not ech.contains(x):
                self.reps.append(v.copy())
                ech.add(x)
        self.k = len(self.reps)
        self.reps = np.array(self.reps, dtype=np.int64)
        # quotient coordinates: S = stab basis rows + reps (basis of ker P)
        S_rows = [int_to_vec(x, self.n) for x in self.stab_rows_int] + list(self.reps)
        self.S = np.array(S_rows, dtype=np.int64)
        _, _, self.S_pivots = gf2_rref_transform(self.S)
        S_sub = self.S[:, self.S_pivots]
        self.S_inv = gf2_inv(S_sub)
        assert self.S_inv is not None, "S_sub not invertible"
        assert (S_sub @ self.S_inv) % 2 is not None
        # sanity: coords of rep i = unit at stab_dim + i
        sd = len(self.stab_rows_int)
        for i, rep in enumerate(self.reps[:3]):
            co = self.quotient_coords(rep[None, :])[0]
            assert co[sd + i] == 1 and co.sum() == 1, (name, i, co)
        # projection data for GE fill: R (rank x n pivot rows), E
        self.Rp = self.R[:self.rank]
        self.Ep = self.E[:self.rank]
    def quotient_coords(self, D):
        Dp = (D[:, self.S_pivots] @ self.S_inv) % 2
        return Dp.astype(np.int64)
    def logical_bits_of_diff(self, D):
        co = self.quotient_coords(D)
        return co[:, len(self.stab_rows_int):]
    def project_batch(self, syn, X0):
        """Given syndromes syn (T x rankrows) and prescribed full assignments X0,
        fill pivot vars from RREF equations. syn here is full P*error (m rows);
        equations use first `rank` transformed rows: rhs = E_p @ syn.T."""
        X = X0.copy()
        rhs = (syn @ self.Ep.T) % 2  # T x rank
        free_part = (X0[:, self.free] @ self.Rp[:, self.free].T) % 2
        X[:, self.pivots] = (rhs + free_part) % 2
        return X

def bp_syndrome_batch(P, syn, p, iters=30, alpha=0.875):
    # alpha: normalized min-sum scaling (0.875 selected by alpha_test.py sweep;
    # unnormalized alpha=1.0 was catastrophically worse on BB144: 22.5% vs 0.7% block fail at p=0.03)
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

def four_cycles(P):
    G = (P.T @ P)
    cnt = 0
    n = P.shape[1]
    iu = np.triu_indices(n, 1)
    shared = G[iu]
    cnt = int(np.sum(shared * (shared - 1) // 2))
    return cnt

def poisson_binomial_pmf(probs):
    pmf = np.array([1.0])
    for p in probs:
        pmf = np.convolve(pmf, [1 - p, p])
    return pmf

def run_code(l, m, label, ps, trials, t_ruleC_p=None, ruleC_shots=300, ruleC_S=48):
    t_start = time.time()
    HX, HZ = build_bb(l, m)
    n = HX.shape[1]
    orth = bool(np.all((HX @ HZ.T) % 2 == 0))
    # sectors: X errors detected by HZ; Z errors detected by HX
    secX = Sector(HZ, HX, "X"); secZ = Sector(HX, HZ, "Z")
    k = secX.k
    assert secZ.k == k == 12, (secX.k, secZ.k)
    # dual label matrices: for X-sector errors, label via Z reps pairing
    def dual_matrix(sector, other_sector):
        # reps of `sector` (errors) paired with reps of other_sector
        A = (sector.reps @ other_sector.reps.T) % 2  # A_ij = rep_i . otherrep_j
        ATinv = gf2_inv(A.T)
        assert ATinv is not None
        D = (ATinv @ other_sector.reps) % 2
        # verify D @ rep_i = unit_i
        lab = (secX.reps @ D.T) % 2 if sector is secX else (secZ.reps @ D.T) % 2
        assert np.array_equal(lab, np.eye(k, dtype=np.int64)), (label, sector.name)
        return D
    DX = dual_matrix(secX, secZ)
    DZ = dual_matrix(secZ, secX)
    supX = [np.where(DX[j])[0] for j in range(k)]
    supZ = [np.where(DZ[j])[0] for j in range(k)]
    overlapX = (secX.reps @ secX.reps.T) % 2  # placeholder overwritten below
    # support overlap counts (integers, not mod2)
    ovX = secX.reps @ secX.reps.T
    ovZ = secZ.reps @ secZ.reps.T
    info = {"label": label, "l": l, "m": m, "n": int(n), "k": int(k),
            "rankX": int(secX.rank), "rankZ": int(secZ.rank), "orth": orth,
            "four_cycles_Xsector": four_cycles(HZ), "four_cycles_Zsector": four_cycles(HX),
            "dual_support_sizes_X": [int(len(s)) for s in supX],
            "dual_support_sizes_Z": [int(len(s)) for s in supZ]}
    print(f"{label}: n={n} k={k} ranks {secX.rank}/{secZ.rank} orth={orth} "
          f"4cycles={info['four_cycles_Xsector']}/{info['four_cycles_Zsector']}", flush=True)
    per_p = []
    calib_store = {}
    ruleC_results = []
    for p in ps:
        failsA_bits_all = []; failsB_bits_all = []
        disag_logical = disag_shots = winA = winB = tie = 0
        tot_logical = 0
        probs_all = []; truths_all = []
        for (sector, Dmat, sups) in [(secX, DX, supX), (secZ, DZ, supZ)]:
            P = sector.P
            # chunked trials
            done = 0
            shot_idx_global = 0
            while done < trials:
                F = min(500, trials - done)
                e = (rng.random((F, n)) < p).astype(np.int64)
                syn = (e @ P.T) % 2
                hard, tot = bp_syndrome_batch(P, syn, p, iters=30)
                estA = sector.project_batch(syn, hard)
                assert np.all((estA @ P.T) % 2 == syn)
                true_lab = (e @ Dmat.T) % 2
                labA = (estA @ Dmat.T) % 2
                # Rule B marginal via dual supports
                q = 1.0 / (1.0 + np.exp(np.clip(tot, -30, 30)))  # P(e_i=1)
                tvals = 1 - 2 * q
                probsB = np.zeros((F, k))
                for j in range(k):
                    prod = np.prod(tvals[:, sups[j]], axis=1)
                    probsB[:, j] = (1 - prod) / 2
                labB = (probsB > 0.5).astype(np.int64)
                fA = (labA != true_lab).astype(np.int64)
                fB = (labB != true_lab).astype(np.int64)
                failsA_bits_all.append(fA); failsB_bits_all.append(fB)
                disag_logical += int(np.sum(labA != labB))
                disag_shots += int(np.sum(np.any(labA != labB, axis=1)))
                winA += int(np.sum((fA == 0) & (fB == 1)))
                winB += int(np.sum((fB == 0) & (fA == 1)))
                tie += int(np.sum((fA == fB)))
                tot_logical += F * k
                probs_all.append(probsB.ravel()); truths_all.append(true_lab.ravel())
                # Rule C on subset at chosen p
                if t_ruleC_p is not None and abs(p - t_ruleC_p) < 1e-12:
                    take = min(ruleC_shots, F)
                    for sidx in range(take):
                        qq = q[sidx]
                        samp = (rng.random((ruleC_S, n)) < qq[None, :]).astype(np.int64)
                        syn_rep = np.repeat(syn[sidx:sidx+1], ruleC_S, axis=0)
                        cand = sector.project_batch(syn_rep, samp)
                        labs = (cand @ Dmat.T) % 2
                        wts_raw = cand.sum(axis=1) * np.log(p / (1 - p))
                        wts = np.exp(wts_raw - wts_raw.max())
                        # group by label
                        groups = {}
                        for si in range(ruleC_S):
                            key = tuple(labs[si].tolist())
                            groups[key] = groups.get(key, 0.0) + float(wts[si])
                        best_lab = np.array(max(groups, key=groups.get), dtype=np.int64)
                        # weighted marginal majority
                        marg = np.zeros(k)
                        for key, w in groups.items():
                            marg += w * np.array(key)
                        labC = (marg > 0.5 * sum(groups.values())).astype(np.int64)
                        ruleC_results.append({
                            "sector": sector.name,
                            "true": true_lab[sidx].tolist(),
                            "A": labA[sidx].tolist(), "B": labB[sidx].tolist(),
                            "Cjoint": best_lab.tolist(), "Cmarg": labC.tolist(),
                            "n_candidates": int(ruleC_S), "n_groups": len(groups)})
                done += F; shot_idx_global += F
        fAall = np.vstack(failsA_bits_all); fBall = np.vstack(failsB_bits_all)
        probs_all = np.concatenate(probs_all); truths_all = np.concatenate(truths_all)
        # correlation (Rule A failures, pooled sectors)
        pj = fAall.mean(axis=0)
        joint = (fAall.T @ fAall) / fAall.shape[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            lift = joint / np.outer(pj, pj)
        # MI matrix
        MI = np.zeros((k, k))
        for a in range(k):
            for b in range(k):
                mi = 0.0
                for (x, y) in [(0,0),(0,1),(1,0),(1,1)]:
                    pab = float(np.mean((fAall[:, a] == x) & (fAall[:, b] == y)))
                    pa = float(np.mean(fAall[:, a] == x)); pb = float(np.mean(fAall[:, b] == y))
                    if pab > 0 and pa > 0 and pb > 0:
                        mi += pab * np.log(pab / (pa * pb))
                MI[a, b] = mi / np.log(2)
        bursts = fAall.sum(axis=1)
        burst_obs = np.bincount(bursts, minlength=k+1) / len(bursts)
        burst_null = poisson_binomial_pmf(pj)
        # calibration of Rule B probs
        bins = np.linspace(0, 1, 11); ece = 0.0; bin_stats = []
        for bi in range(10):
            mask = (probs_all >= bins[bi]) & (probs_all < bins[bi+1] if bi < 9 else probs_all <= bins[bi+1])
            if mask.sum() > 0:
                acc = float(truths_all[mask].mean()); conf = float(probs_all[mask].mean())
                ece += mask.mean() * abs(acc - conf)
                bin_stats.append([float(conf), acc, int(mask.sum())])
        # AUC for failure prediction: score = uncertainty = -|prob-0.5|... use prob distance from hard label as confidence of flip; failure = labelB wrong.
        # score for being wrong: use probsB entropy proxy = -abs(probs-0.5) is higher (less negative) when uncertain -> use -abs(...)
        # truths here are true label=1 events; failure of B = (probs>0.5)!=truth. AUC computed below with score7500
        scores = -np.abs(probs_all - 0.5)
        yfail = ((probs_all > 0.5).astype(int) != truths_all).astype(int)
        try:
            auc = float(stats.rankdata(scores)[yfail == 1].mean() - (yfail.sum() * (yfail.sum() + 1) / 2) / max(yfail.sum(), 1) / max((1 - yfail).sum(), 1)) if 0 < yfail.sum() < len(yfail) else None
            # proper Mann-Whitney AUC
            ranks = stats.rankdata(scores)
            n1 = int(yfail.sum()); n0 = int(len(yfail) - n1)
            auc = float((ranks[yfail == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
        except Exception:
            auc = None
        off = ~np.eye(k, dtype=bool)
        lift_off = lift[off]
        ov_off = ovX[off] if label == "BB144" else ovX[off]
        # overlap predictor correlation (logged; X-sector overlaps as representative)
        try:
            r_pear = float(np.corrcoef(np.log(np.clip(lift_off, 1e-9, None)), ovX[off].astype(float))[0, 1])
            r_spear = float(stats.spearmanr(np.log(np.clip(lift_off, 1e-9, None)), ovX[off].astype(float)).statistic)
        except Exception:
            r_pear = r_spear = None
        rec = {"p": p, "trials_sector_pooled": int(fAall.shape[0]),
               "per_logical_rate_A": [float(x) for x in pj],
               "per_logical_rate_B": [float(x) for x in fBall.mean(axis=0)],
               "block_LER_A": float(np.mean(fAall.any(axis=1))), "block_LER_B": float(np.mean(fBall.any(axis=1))),
               "expected_wrong_A": float(fAall.sum(axis=1).mean()), "expected_wrong_B": float(fBall.sum(axis=1).mean()),
               "disagree_logical_frac": disag_logical / tot_logical, "disagree_shot_frac": disag_shots / fAall.shape[0],
               "logical_wins_A_only": winA, "logical_wins_B_only": winB,
               "lift_offdiag_mean": float(np.nanmean(lift_off)), "lift_offdiag_max": float(np.nanmax(lift_off[np.isfinite(lift_off)])) if np.any(np.isfinite(lift_off)) else None,
               "lift_matrix": [[None if not np.isfinite(v) else float(v) for v in row] for row in lift],
               "MI_offdiag_mean_bits": float(MI[off].mean()), "MI_offdiag_max_bits": float(MI[off].max()),
               "MI_matrix": [[float(v) for v in row] for row in MI],
               "burst_obs": [float(x) for x in burst_obs], "burst_null_indep": [float(x) for x in burst_null[:len(burst_obs)]],
               "calibration_bins_conf_acc_n": bin_stats, "ECE": float(ece), "AUC_failure": auc,
               "overlap_pearson_loglift": r_pear, "overlap_spearman_loglift": r_spear}
        per_p.append(rec)
        calib_store[str(p)] = bin_stats
        print(f"[{label}] p={p}: blockA={rec['block_LER_A']:.4f} blockB={rec['block_LER_B']:.4f} "
              f"EwrongA={rec['expected_wrong_A']:.3f} B={rec['expected_wrong_B']:.3f} "
              f"liftmax={rec['lift_offdiag_max']} ECE={ece:.3f} AUC={auc} elapsed={time.time()-t_start:.0f}s", flush=True)
    # Rule C summary
    rc = {}
    if ruleC_results:
        def err_rate(key):
            return float(np.mean([np.any(np.array(r["true"]) != np.array(r[key])) for r in ruleC_results]))
        def ham_rate(key):
            return float(np.mean([np.sum(np.array(r["true"]) != np.array(r[key])) for r in ruleC_results]))
        rc = {"n_shots": len(ruleC_results), "p": t_ruleC_p,
              "block_err_A": err_rate("A"), "block_err_B": err_rate("B"),
              "block_err_Cjoint": err_rate("Cjoint"), "block_err_Cmarg": err_rate("Cmarg"),
              "exp_wrong_A": ham_rate("A"), "exp_wrong_B": ham_rate("B"),
              "exp_wrong_Cjoint": ham_rate("Cjoint"), "exp_wrong_Cmarg": ham_rate("Cmarg")}
        print(f"[{label}] RuleC subset: {rc}", flush=True)
    info["per_p"] = per_p; info["ruleC"] = rc; info["seconds"] = round(time.time() - t_start, 1)
    return info

results = {"codes": {}}
ps = [0.03, 0.05, 0.07, 0.09]
results["codes"]["BB72"] = run_code(6, 6, "BB72", ps, trials=3000, t_ruleC_p=0.05, ruleC_shots=150, ruleC_S=48)
results["codes"]["BB144"] = run_code(12, 6, "BB144", ps, trials=3000, t_ruleC_p=0.05, ruleC_shots=150, ruleC_S=48)
json.dump(results, open(os.path.join(OUT, "results_joint.json"), "w"), indent=2)

# Figures for BB144 (mid p index1 = 0.05)
for code_label in ["BB72", "BB144"]:
    d = results["codes"][code_label]
    mid = d["per_p"][1]
    lift = np.array([[np.nan if v is None else v for v in row] for row in mid["lift_matrix"]], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(np.log2(np.clip(lift, 1e-6, None)), vmin=-2, vmax=3, cmap="RdBu_r")
    ax.set_title(f"{code_label} inter-logical failure lift (log2), p={mid['p']}, Rule A")
    ax.set_xlabel("Logical j"); ax.set_ylabel("Logical i"); fig.colorbar(im, ax=ax, label="log2 lift (0 = independent)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_lift_{code_label}.png"), dpi=200); plt.close(fig)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    m = np.arange(len(mid["burst_obs"]))
    ax1.bar(m - 0.18, mid["burst_obs"], width=0.36, label="Observed")
    ax1.bar(m + 0.18, mid["burst_null_indep"], width=0.36, label="Independent null")
    ax1.set_xlabel("# simultaneous logical failures (per sector)"); ax1.set_ylabel("Probability")
    ax1.set_title(f"{code_label}: burst distribution, p={mid['p']}"); ax1.legend(); ax1.grid(alpha=0.3)
    cal = mid["calibration_bins_conf_acc_n"]
    if cal:
        ax2.plot([c[0] for c in cal], [c[1] for c in cal], marker='o')
        ax2.plot([0, 1], [0, 1], '--', color='grey')
        ax2.set_xlabel("Rule B predicted P(label=1) (bin mean)"); ax2.set_ylabel("Observed frequency")
        ax2.set_title(f"{code_label}: Rule B calibration (ECE={mid['ECE']:.3f})"); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_burst_cal_{code_label}.png"), dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    pp = [r["p"] for r in d["per_p"]]
    ax.plot(pp, [r["block_LER_A"] for r in d["per_p"]], marker='o', label="Rule A (BP+GE hard)")
    ax.plot(pp, [r["block_LER_B"] for r in d["per_p"]], marker='s', label="Rule B (marginal)")
    ax.set_yscale('log'); ax.set_xlabel("Per-sector bit-flip rate p"); ax.set_ylabel("Block (any-of-12) failure rate")
    ax.set_title(f"{code_label}: decision-rule comparison, block loss"); ax.grid(True, which='both', alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_rules_{code_label}.png"), dpi=200); plt.close(fig)
print("DONE joint research")
