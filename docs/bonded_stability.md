# Bonded stability: junction angles and restricted bending (decision record, 2026-11-28/29)

Ten drug-like molecules (ponatinib PONA, imatinib IMAT, nilotinib NILO, bosutinib BOSU, sorafenib SORA, apixaban APIX,
sildenafil SILD, rosuvastatin ROSU, telmisartan TELM, fluticasone propionate FLUT) were built with Haiku 5.5 and
tested with 20 ns of MD in Martini water (20 fs, CPU). Six of nine models crashed. The causes, the rules adopted and
the evidence are below. Runs: `runs/drug_haiku-20261128/` (models rebuilt without the agent in `rebuild/<ID>/`).

## The rules as implemented (`core/d5bonded/terms.py`)

| Rule | What | Code |
|---|---|---|
| J1 | An angle with two beads in one rigid group is dropped only when its third bead is in **no** rigid group (a true substituent: two bridge bonds and a position term fix it). An angle across a bond between two rigid groups is fitted like a chain angle | `build_terms`, angles |
| J2 | A substituent's angles to its rigid group are dropped only if its position term exists. When the position term is dropped (bridge triangle nearly straight, so the improper is singular), those angles are fitted like chain angles (user decision 2026-11-29; BOSU bead 3, SILD bead 14) | `build_terms`, `positioned` |
| B1 | An angle of a kept **proper** dihedral becomes ReB (GROMACS angle funct 10) when its fitted cosine-harmonic potential reaches 180 deg below 5 kT: 1/2 k (1 + cos t0)^2 < `REB_BARRIER_KT` kT. An angle of such a dihedral dropped as unrestrained (k below kT) gets ReB from its fitted values | `_restricted_bending` |
| B2 | An angle of an **improper** (substituent position term, ring planarity) is treated alike, with the barrier to the nearer singular end, 0 or 180 deg. An angle whose three beads are in one rigid group is skipped (constraints fix it). An angle without a term (a substituent's bridge angle, closed into a triangle by its bridge bonds) is fitted from the ensemble and **always added**: ReB below 5 kT, cosine-harmonic otherwise | `_restricted_bending_impropers` |
| B3 | ReB keeps theta0 and the curvature at theta0: k_ReB = k_cos sin^2 theta0, so the timestep cap of the cosine-harmonic angle carries over | both |
| C1 | The itp has a comment line above every angle of a proper or improper dihedral: why it is ReB, or, for a cosine-harmonic angle, its barrier and the ReB k that may improve stability if the model is unstable. The same values are in `bonded.json` (`dihedral_angle` on the angle record) | `_dihedral_angle_notes`, `cgbuild.py` itp writer |

ReB: V = 1/2 k (cos t - cos t0)^2 / sin^2 t (Bulacu et al. 2013). Near t0 it is 1/2 k (t - t0)^2; its wall diverges
at 0 and 180 deg, where a dihedral that contains the angle is undefined (Souza 2021 SI C4).

User decisions: ReB only on angles of a dihedral, not on every angle; the threshold stays at 5 kT (not raised, not
lowered); no dropping of dihedrals whose angle exceeds 140 deg; TELM left as it is; harness test stages keep random
thermostat seeds.

## Evidence

### J1: the junction angle was a bug

The substituent rule dropped any angle with two beads in one rigid group, without checking that the third was a
substituent. At a bond between two rigid groups (biaryl, aryl-NH-aryl links) there is no bridge and no position term,
so the angles across it had no term while the dihedral across it was kept. They straightened and the dihedral
diverged: IMAT 10-12-13-14, NILO 11-13-14-16, APIX 4-3-5-13, ROSU 3-4-9-11, SILD 2-5-7-8. Refusing a bead that holds
atoms of two ring systems (`docs/virtual_sites.md`) made such bonds common. Fused systems are not affected (one merged
group): naproxen, caffeine, carbamazepine and the 11 molecules of `runs/drug_trial-20261126` keep their terms.

### MD stability, three replicas of 20 ns per model (seeds 1-3, `ld-seed` fixed so a crash reproduces)

| Model | Before J1 (1 run) | J1 + B1 | J1 + B1 + B2 |
|---|---|---|---|
| PONA | stable | 3/3 | 3/3 |
| IMAT | crash 1.5 ns | 3/3 | 2/3 (crash 14.4 ns) |
| NILO | crash 1.7 ns | 3/3 | 3/3 |
| BOSU | crash 6 ns | 3/3 | 3/3 |
| SORA | crash 16 ns | 3/3 | 3/3 |
| APIX | crash about 2 ns | 1/3 | 3/3 |
| SILD | stable (1/2 on a rerun) | 2/3 | 3/3 |
| ROSU | crash at once | 3/3 | 3/3 |
| FLUT | stable (1/2 on a rerun) | 3/3 | 3/3 |
| TELM | test failed | 0/3 | test failed (eq2) |

The thermostat seed changes the outcome: a single run is one sample. Results: `rebuild/replicas_reb_v1_results.jsonl.txt`
(J1 + B1), `rebuild/progress_reb2` (J1 + B1 + B2).

### B2: substituent position terms

- APIX seed 1: substituent bead 1, bridged to ring beads 2 and 4 by soft bonds (k 1531, 1356), has no term on angle
  2-4-1. In MD it reached 2.8 deg (OPLS minimum 26.7 deg) and the position term 3-2-4-1 became singular.
- SILD seed 3 (step-resolved): bead 1, bridged to 2 and 5, moved into line with them in about 8 steps (2-5-1 to
  0.2 deg, OPLS minimum 16.3; 5-2-1 to 179.6 deg, OPLS maximum 136.7) and the position term 6-2-5-1 blew up. Its fitted
  angle reaches 0 deg only at 6.7 kT, so a ReB-only rule adds nothing; hence "always add".

### Remaining failures: flank angles just above 5 kT

- IMAT seed 3 (step-resolved, crash at 14.39 ns): angle 12-13-14 (theta0 97.1, k 37.9, barrier 5.9 kT; OPLS maximum
  109 deg) went from 141 to 179.6 deg in 8 steps; the Fourier dihedral 10-12-13-14 diverged.
- TELM eq2 (reproduced with its logged seed): angle 12-14-16 (theta0 152.6, k 2334, barrier 5.97 kT) reached 178.3 deg;
  the harmonic torsion 13-12-14-16 diverged. TELM's earlier MD crashes (1-3 ns) are the same angle.

Both are left as they are (user decision). Their itp comments name the angle and the ReB k that may stabilise them.

## Tools

- `runs/drug_haiku-20261128/rebuild.py ID`: rebuild one model without the agent (stage 4, build, test, finalize);
  earlier MD runs are moved to `previous_<UTC>/`, never deleted.
- `run_md.py MOLDIR SEED THREADS`: 20 ns test with a fixed `ld-seed`.
- `diag3.py MOLDIR SEED`: reproduce a crash with frames every 10 steps, molecule made whole across the box.
- `step_terms.py STEPDIR`: energy and geometry of every bonded term at each step before a crash. A Fourier dihedral's
  energy stays bounded while its force diverges, so read the flank angles, not only the energies.

## Audit against "all possible bonded terms" (2026-11-29)

`runs/drug_haiku-20261128/audit_bonded.py` lists, per model, every bond (beads holding AA-bonded atoms), angle (path
i-j-k) and dihedral (path i-j-k-l) that is missing from the topology, with stage 4's reason checked against the model and
the OPLS ensemble, and every term beyond that list (triangulating constraints, bridge bonds, impropers). Before J2 every
difference in the 10 models had a valid reason except BOSU 3-4-5 and SILD 7-8-14: dropped as fixed by a position term
that had itself been dropped. After J2: none. Not checked: a dihedral whose central bond lies inside a rigid group is
never considered by stage 4 (no record); when one of its end beads lies outside the group, that bead's out-of-plane
position rests on other terms (position term for a substituent, angles at a ring-ring junction).

## Other findings

- The stage-4 ensemble is built once, in the research step (`research/ensemble_d5.npz`, keyed on SMILES, topology,
  settings and seed), and reused by stage 4 and repairs. Live run of nilotinib (`runs/live_reuse-20261129`): stage 4
  1.3 s (about 200 s before); SASA check reads the saved frames.
- Harness test stages (eq1, eq2, smoke) set no `ld-seed`, so a test pass or fail is not reproducible; kept as is.
- GROMACS on this machine: 2 threads per run, 5 runs at a time on 10 cores, about 18,000 ns/day per run for a
  900-bead system.

## Open

- The proper-dihedral rule (B1) checks only the 180 deg end; an angle going to 0 deg is guarded by `BEND_LOW_DEG`
  in the ensemble only.
- A bridge angle added by B2 adds stiffness on top of the bridge bonds, so its MD spread may be narrower than OPLS.
- `runner.py` and `derive_bonded.py` time with `time.time()`; a WSL clock jump inflated two `commands.jsonl` entries.
