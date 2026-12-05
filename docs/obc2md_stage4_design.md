# Stage 4: replace the D5 ensemble with OPLS/OBC2 MD in NumPy (design note, 2026-12-03; implemented)

## Decision and evidence
Stage 4 fits bonded terms to an atomistic ensemble. That ensemble changes from D5 (harmonic superposition around
conformer minima) to OPLS-AA + GBSA-OBC2 molecular dynamics run by a NumPy engine (`core/obc2md.py`): 8 replicas,
500 ps production in total (62.5 ps each), a frame every 0.5 ps (1000 frames), no equilibration, starts from RDKit
ETKDG + MMFF conformers re-minimized under OPLS/OBC2. User decisions 2026-12-03; OPLS/TIP3P parameters are a
reference, not a gold standard.

| evidence | where |
|---|---|
| 0.5-1 ns OBC2 MD beats D5 against OPLS/TIP3P 10 ns (3 ref50 chains): dihedral V_rms 0.54-0.70 vs 1.26 kJ/mol, angle ktheta bias x0.75-0.93 vs x0.53 | runs/d5_vs_obc2md-20261203/REPORT.md |
| DABI (drug, harness mapping, 56 terms): 8 x 62.5 ps dihedral V_rms 0.20-0.39 vs D5 0.58; angle ktheta x1.38-1.50 vs D5 x1.92 | runs/drug_ref_dabi-20261203/REPORT.md, runs/obc2md_timestep-20261203 |
| NumPy engine = OpenMM within sampling noise (DABI 8 x 125 ps, same starts, same Hamiltonian) | runs/numpy_md_check-20261203 |
| batched energies and gradients = `OplsObc2` (validated against OpenMM) to round-off; float32 slow group 1e-5 relative force error | obc2md.py parity checks |
| integrator: 1 fs inner x 4 (4 fs outer), HMR 3 or 4 amu, no constraints: 299.5 +/- 0.8 and 299.9 +/- 0.7 K at 300 K (M171, 8 x 250 ps); single 4 fs step diverges; 2 fs inner runs cold | runs/obc2md_timestep-20261203 |
| start selection must fix slow isomers: equal-weight replicas in the minor amide isomer (25-37 %) wrecked DABI's angles | runs/drug_ref_dabi-20261203/REPORT.md |
| cost per molecule, 1 thread: DABI 105 s (starts 9.5 s, MD 96 s), M171 33 s; D5 was 36-201 s on the same molecules | runs/obc2md_timestep-20261203 |

## What changes

### 1. `core/obc2md.py` becomes the ensemble engine (done)
- `BatchedOplsObc2`, `run_md`, `hmr_masses`, `select_starts`, `obc2_ensemble` as drafted; remove the DRAFT line.
- Add mirroring for achiral molecules (z-reflected copy of every frame, same weight), as D5 did: dihedral
  distributions become exactly symmetric, and the existing fits and the ref50 comparisons assume it.
- `obc2_ensemble` returns an object with the fields `derive_bonded` uses today (`xyz_nm`, `weights`, `atoms`, `info`),
  so `build_terms`, `virtual_site_parameters`, the npz outputs and the SASA code read it unchanged.
- Slow isomers with two topologically equivalent substituents on one end (an N(CH3)2 amide) are not isomers and are
  not tracked; tracking them cost loperamide 9 of its 12 starts (found in the live rebuild, fixed 2026-12-03).
- Failure modes: `FloatingPointError` (MD diverged) and topology errors become `TopologyError`-style failures, so
  stage 4 reports `blocked` as now. No silent fallback to D5.

### 2. `core/derive_bonded.py`
- `derive_ensemble`: calls `obc2_ensemble(smiles, model, perm, T, seed=env["random_seed"], **env["bonded"] settings)`
  instead of `d5_ensemble`. Energy model unchanged (`energy_model(t)`: OPLS + OBC2 + polar-H LJ).
- Cache: `research/ensemble_d5.npz` -> `research/ensemble_md.npz`; the key is the same tuple (SMILES, topology hash or
  engine, `env["bonded"]`, seed, T), so any setting change rebuilds it. Old D5 caches are never read.
- `bonded.json`:
  - `method`: "OPLS-AA/GBSA-OBC2 MD (NumPy r-RESPA Langevin) + Boltzmann inversion".
  - `SOURCE` locator: "ensemble record; OBC2 MD + Boltzmann inversion".
  - `ensemble` record replaced: `n_replicas`, `prod_ps_total`, `ps_per_replica`, `save_ps`, `n_frames`, `mirrored`,
    `dt_inner_fs`, `n_inner`, `h_mass_amu`, `friction_per_ps`, `slow_dtype`, `temperature_per_replica_K`, and the
    start record (`n_embed`, `n_pool`, `n_same_state`, slow torsions with their state, start energies, competing
    isomer states).
  - `energy_model.conformer_search` text updated (ETKDGv3 + MMFF94 starts, re-minimized under the energy model).
  - flags: drop `collapsed_minima_discarded` and `conformer_search_not_saturated` (D5-specific); add
    `competing_isomer_state` (another slow-isomer state within 2 kcal/mol of the lowest start; the ensemble holds only
    the lowest state) and `md_temperature_off` (mean kinetic temperature more than 2 % from the target). Keep
    `large_atomic_charge`, `supplied_topology_notes`.

### 3. `environment.json`
```json
"bonded": {"method": "md_opls_obc2_numpy", "n_replicas": 8, "prod_ps_total": 500.0, "save_ps": 0.5,
           "dt_inner_fs": 1.0, "n_inner": 4, "h_mass_amu": 4.0, "friction_per_ps": 1.0,
           "start_n_embed": 50, "start_pool": 12}
```
D5 keys (`n_conformers`, `n_samples_per_minimum`, `hess_e_window_kcal_mol`, `mmff_e_window_kcal_mol`) removed.

### 4. `core/sasa_check.py`
- `regenerate_atoms` calls `d5_ensemble` directly: switch it to `derive_bonded.derive_ensemble` (one code path).
- `research_ensemble` and `partition_sasa` are unchanged (they already go through `derive_ensemble`). The resampling of
  4000 frames by weight becomes a plain use of all frames (weights are uniform; 1000-2000 frames).

### 5. `core/cgbuild.py`
- Report text (line ~1361: conformers, minima used, effective minima, top weight) becomes replicas x ps, frames,
  mean temperature, start isomer flags.
- Validation messages that name D5 (if any) updated.

### 6. Prompts and docs
- `prompts/stages/4_bonded.md`: the method sentence ("conformer minima and Hessians ... no MD ... harmonic
  superposition") becomes "8 short OPLS-AA/OBC2 MD replicas in implicit water, run by the pipeline".
- `prompts/rules.md` line 22 ("Parameterization is MD-free ... runs no dynamics"): stage 4 now runs short implicit-solvent
  AA MD itself; the agent still runs no AA MD, Bartender or iterative fitting. See open decision B.
- `martini_harness/README.md` (D5 row), `README.md`, `HISTORY.md` entry, `docs/bonded_stability.md` (mentions of the
  D5 ensemble and its research-step timing).

### 7. Removed
- `core/aabonded/ensemble.py` (D5). The rest of `aabonded/` stays (energy, opls, fit, geometry, terms, mapping): they are
  the force field, fits and term rules, not D5. See open decision A on the package name.

### 8. Tests
- New `tests/test_obc2md.py` (fast, seconds):
  - batched fast + slow energies and gradients equal `OplsObc2.energy_terms` per replica (float64 to 1e-9, float32
    slow group to 1e-4 relative);
  - `hmr_masses` keeps the total mass and leaves no non-positive mass;
  - `select_starts` on an N-aryl tertiary amide returns starts in one amide state, and records the competing state;
  - a short MD (8 x 5 ps, small molecule) stays finite and within 5 % of the target temperature.
- `tests/golden/expected/{CHXO,PIPL,PHAC}.json`: regenerated with `make_golden.py`; the diff is reviewed term by term
  (bonded parameters and the ensemble record change by design; mapping, typing and masses must not).

## Cost and behaviour in a run
- Research step: the ensemble is built there once (as now) and reused by stage 4 and repairs. D5 took 63-490 s per
  molecule in batch 4; the MD takes about 30-110 s on the molecules measured (1 thread).
- Memory: the slow group holds [8, N, N, 3] float32 arrays: 8 MB at N = 150 atoms.
- Determinism: same seed, same machine -> same frames (NumPy RNG, fixed operation order). Across machines float32
  summation may differ in the last bits; the cache key does not cover that, as for D5.

## Decisions (user, 2026-12-03)
- **A.** The package `d5bonded/` is renamed `aabonded/` (energy model, topology, fits, term rules, geometry, mapping).
- **B.** `allow_aa_md_or_qm` is removed from `environment.json`: stage 4 runs OBC2 MD anyway. `prompts/rules.md` says
  the stage-4 MD is part of the fixed method and the agent runs no other AA MD.
- **C.** Achiral molecules get mirrored frames. Not tested yet (user: no test needed for now).
- **D.** Hydrogen mass 4 amu.

## Order of work
1. obc2md.py finalised (mirroring, return object, errors) + tests/test_obc2md.py.
2. derive_bonded.py, environment.json, sasa_check.py, cgbuild.py report.
3. Remove aabonded/ensemble.py; prompts and docs.
4. Regenerate goldens, review the diff, run the full test suite, then one live molecule end to end (e.g. LOPE).

## Status (2026-12-03): implemented
Steps 1-4 done. Tests: tests/test_obc2md.py (6), test_partition/test_calls/test_index (37), test_golden (3, expected
files regenerated after a reviewed diff: only bonded parameters, the ensemble record, the itp and SASA changed;
PHAC's substituent terms are markedly softer). Live check on loperamide (runs/obc2md_live-20261203/REPORT.md): stage 4
100 s, `execution_checked`, CG MD 3 x 20 ns stable (0 LINCS warnings); it found the symmetric-amide start-selection bug
(fixed). Open: LOPE's MD mean temperature was 294.4 K at 298.15 K (-1.3 %, within the 2 % flag); watch on more molecules.

