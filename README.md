# Joint Logical-Coset Decoding and Inter-Logical Failure Correlations in BB Blocks

Research code and results for the colleague direction (independent of Sarfaraj Khan's thesis):
do the 12 logical qubits in a Bivariate Bicycle block fail independently, and does the
final decision rule (physical-MAP vs per-logical marginal vs joint logical-class MAP) matter?

## Contents
- `bb_check.py` — verifies BB [[72,12,6]] / [[144,12,12]] constructions (Bravyi et al. polynomials)
- `bb_joint_research.py` — main study: batched syndrome BP (normalised Min-Sum, alpha=0.875),
  Rules A/B/C, correlation lift/MI/burst analysis, calibration. Results in `results_joint/`
- `osd_subset.py` — reliability-ordered OSD-0 robustness subset
- `alpha_test.py` — Min-Sum normalisation sweep (alpha=1.0 is catastrophically worse; use 0.875)
- `decomposition_basis_holdout.py` — converged/unconverged burst decomposition,
  logical-basis sensitivity (GL(12,2) mixing), held-out seed replication
- `selective_routing.py` — selective OSD escalation policies
- `canonical_selective_ruleC.py` — weight-reduced logical basis, per-logical selective solver,
  Rule C v2 (OSD-list joint aggregation) with McNemar tests
- `space_time_phenomenological.py` — repeated-rounds data+measurement error model
- `clustering_experiment.py`, `burst_fix_experiment.py` — post-processing comparisons

## Key findings (phenomenological, per-sector bit-flip)
- Logical failures are bursty and mostly common-cause: on BB144 at p=0.03, 96.9% of
  double-failure events come from the 1.9% of shots where BP does not converge.
- Per-logical marginal rule (B) does not beat the physical candidate (A) on expected
  wrong logicals in the good regime; sampled joint Rule C gave a small consistent gain.
- Per-logical posteriors are well calibrated (ECE ~0.002-0.004 at low p, AUC ~0.97).

## Status / limitations
- Phenomenological noise only so far; Stim circuit-level DEMs pending a desktop
  (no Stim distribution exists for Termux/aarch64 — verified).
- Own NumPy BP+GE/OSD-0 implementations, not `ldpc` reference decoders yet.
- Logical basis is a greedy weight-reduced basis; canonical Bravyi basis check pending.

## Run
```
pip install numpy scipy matplotlib
python3 bb_joint_research.py   # main study (~3 min)
python3 decomposition_basis_holdout.py
python3 burst_fix_experiment.py
```
All results regenerate from fixed seeds into `results_joint/`.
