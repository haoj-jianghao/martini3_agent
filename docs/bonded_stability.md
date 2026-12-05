# Bonded stability: junction angles, restricted bending, bridge bonds (decision record, 2026-11-28/29)

Ten drug-like molecules (ponatinib PONA, imatinib IMAT, nilotinib NILO, bosutinib BOSU, sorafenib SORA, apixaban APIX,
sildenafil SILD, rosuvastatin ROSU, telmisartan TELM, fluticasone propionate FLUT) were built with Haiku 5.5 and
tested with 20 ns of MD in Martini water (20 fs, CPU). Six of nine models crashed. The causes, the rules adopted and
the evidence are below. Runs: `runs/drug_haiku-20261128/` (models rebuilt without the agent in `rebuild/<ID>/`).
A third batch of ten (loperamide LOPE, glibenclamide GLIB, glimepiride GLIM, ketoconazole KETO, fexofenadine FEXO,
bilastine BILA, ebastine EBAS, repaglinide REPA, empagliflozin EMPA, dabigatran DABI; `runs/drug_haiku3-20261129/`)
led to rules J3, T1, B4 and B5.

## The rules as implemented (`core/aabonded/terms.py`)

| Rule | What | Code |
|---|---|---|
| J1 | An angle with two beads in one rigid group is dropped only when its third bead is in **no** rigid group (a true substituent: two bridge bonds and a position term fix it). An angle across a bond between two rigid groups is fitted like a chain angle | `build_terms`, angles |
| J2 | A substituent's angles to its rigid group are dropped only if its position term exists. When the position term is dropped (bridge triangle nearly straight, so the improper is singular), those angles are fitted like chain angles (user decision 2026-11-29; BOSU bead 3, SILD bead 14) | `build_terms`, `positioned` |
| B1 | An angle of a kept **proper** dihedral becomes ReB (GROMACS angle funct 10) when its fitted cosine-harmonic potential reaches 180 deg below 5 kT: 1/2 k (1 + cos t0)^2 < `REB_BARRIER_KT` kT. An angle of such a dihedral dropped as unrestrained (k below kT) gets ReB from its fitted values | `_restricted_bending` |
| B2 | An angle of an **improper** (substituent position term, ring planarity) is treated alike, with the barrier to the nearer singular end, 0 or 180 deg. An angle whose three beads are in one rigid group is skipped (constraints fix it). An angle without a term (a substituent's bridge angle, closed into a triangle by its bridge bonds) is fitted from the ensemble and **always added**: ReB below 5 kT, cosine-harmonic otherwise | `_restricted_bending_impropers` |
| J3 | A position term whose flank angle (bridge beads a, b and the substituent j) fits with theta0 at the singular end (within `REB_MIN_END_DEG` = 1 deg of 0 or 180) is dropped as singular; J2 then fits the substituent's angles to the ring (user decision 2026-11-29; LOPE 13-12-14-2) | `build_terms`, after `_position_term` |
| T1 | The central bond of a torsion must be covalent (a bead pair holding bonded atoms, `graph`). No torsion over a bridge bond: it stands in for the ring's rigidity, and its torsion repeats the twist on the covalent link (LOPE d9/d10, OPLS correlation -1.00; user decision 2026-11-29) | `build_terms`, dihedrals (`covalent`) |
| B5 | A flank angle of a kept torsion that was dropped because its ends are connected ("triangle fixes it") is fitted and added when that triangle has a bond as a side (not only constraints): ReB below 5 kT, cosine-harmonic otherwise. An all-constraint triangle keeps no angle term (the angle is fixed) | `_restricted_bending` |
| B4 | No ReB is written when theta0 lies within 1 deg of 0 or 180 deg (k_ReB = k sin^2 theta0 would be zero). An improper angle that would be added (B2) is then not written, with a `dropped` record; an existing angle stays cosine-harmonic; the itp comment says ReB does not apply (user decision 2026-11-29) | `_reb_degenerate` |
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

### Batch 3 and loperamide: J3, T1, B4, B5

Batch 3 (Haiku 5.5, code `630b8c4`): 7 `execution_checked`, KETO and FEXO `preprocessed` (smoke-run bond mean 0.030 and
0.022 nm from b0, limits 0.0245 and 0.020), LOPE blocked at mapping (see "5-atom terminal-group bead" below). MD 3 x 20 ns:
the nine models 27/27 stable. The audit: every difference valid.

Loperamide's hub bead 2 (quaternary C with the chain and piperidine N, atoms 6-9) is a substituent of two phenyls,
bridged to beads 12 and 14 of one of them. The bridge triangle 2-12-14 (bonds 2-12, k 700, and 2-14, k 2447; constraint
12-14) flattens at 1.7 kT, so "triangle fixes it" held its angles only weakly. In turn:

| Model | Failure | MD 3 x 20 ns |
|---|---|---|
| B2 as before | improper angle 12-14-2 written as ReB with theta0 0.0, k 0.00: its OPLS spread (mean 36.6, 21.6-71.8 deg) fits a cosine-harmonic with its minimum at 0 deg, and k sin^2 0 = 0 | 0/3 (0, 2, 8 ns) |
| + B4 | no term on 12-14-2; bead 2 moved into line with 12 and 14 (12-14-2 to 0 deg, 2-12-14 to 179 deg in 13 steps); position term 13-12-14-2 and torsion 11-2-12-14 singular together | 0/3 (4, 8, 15 ns) |
| + J3, T1, B5 | position term dropped (J3), angle 2-14-13 fitted (J2), torsion 11-2-14-13 on the bridge 2-14 removed (T1), flank 2-12-14 of the kept torsion 11-2-12-14 as ReB (B5) | 3/3 |

### Rebuild of the 19 other models with J3, T1, B4, B5 (`runs/rebuild_all-20261129.*`)

T1 removed 40 torsions over bridge bonds in 18 of the 19 models (0 to 5 per model); B5 added 31 flank angles (2 ReB,
in KETO; the rest cosine-harmonic, mostly with high barriers); J3 dropped no position term outside loperamide. MD 3 x 20
ns: 51/54 replicas complete; the 3 failures are TELM (0-1 ns, its flank angle at 5.97 kT, unchanged by these rules).
Audit: every difference valid in all models. "Before" terms: batch 2 regenerated from `630b8c4` on the same cached
ensembles, batch 3 from its original runs.

### Comparison with Martini Mapper (loperamide)

Martini Mapper fits its bonded terms to 10 ps of gas-phase GFN-FF MD (xtb, no solvent, 0.1 fs, NVT 298 K, 100 frames;
one thread; 61 s for the tool). Its model has 13 constraints (the three phenyl triangles and all four bonds of its hub),
5 bonds, 29 harmonic angles on every path, and 32 dihedrals on every path, commented out by default (`--dihedrals`
enables them; one cosine, k 7-28 kJ/mol). Each phenyl hangs from the hub by one constraint, without bridges. 8 of its
32 dihedrals have a flank angle above 150 deg (1-2-10-11: flanks 156.7 and 154.7 deg, 2 kT to straighten). In the
harness test protocol (3 x 20 ns): dihedrals off 2/3 (LINCS failure at its hub constraint 2-3, 9.2 ns); dihedrals on,
crash in eq2 (195 ps). `runs/drug_haiku3-20261129/martini_mapper_xtb/`, `mapper_md/`.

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

## Mapping: 5-atom terminal-group bead (`core/partition.py`, user decision 2026-11-29)

Loperamide's N,N-dimethylamide CN(C)C=O had no valid partition: the amide is indivisible (the imide/urea relaxation of
2026-11-24 does not apply to a lone amide), its two methyls cannot be lone beads, and 5 atoms exceeded the R size. The
published N,N-dimethylformamide keeps exactly this fragment in one P3a bead (FF300:solvent:DMFD; dimethylacetamide in one
P2ah bead). Rule: a bead may hold 5 heavy atoms when it is an indivisible group with only the single atoms that hang off
it, and it has exactly one bond to the rest of the molecule, so it sits at an end (`terminal_group`; used by `_bead_ok`,
`issues`, `bead_pool` and the build's size check). Of the 51 molecules of all harness runs, only loperamide has such a
bead. Matching a reference bead with H where the target has a substituent was not adopted: it would widen matching for
every molecule.

### Batch 4: natural products and drugs (`runs/drug_haiku4-20261129`, Haiku 5.5, current code)
Ten molecules (cytochalasin B, paeoniflorin, asiatic acid, turkesterone, nomilin, orlistat, nirmatrelvir,
cabozantinib, ticagrelor, sofosbuvir; 34-37 heavy atoms, several all-sp3 fused ring systems, sofosbuvir with P).
Harness: 8 `execution_checked`, 2 `preprocessed` (asiatic acid: eq2 fails; sofosbuvir: smoke bond b4 0.0236 nm off
b0, limit 0.02). MD 3 x 20 ns, seeds 1-3, 2 threads, CPU: all 27 replicas of the 9 tested models stable, no LINCS
warnings (asiatic acid not run, user decision). Cytochalasin B was run twice: the first attempt was blocked by the
batch script (opls-ff-gen writes lower-case file names).

Asiatic acid (pentacyclic triterpene, 12 beads, no rigid group): eq2 at 20 fs crashes within 100 steps with every
seed, eq1 at 10 fs passes. Each bond's period is at least 200 fs (the per-bond cap), but the coupled bond and angle
network of hub beads 3, 5 and 7 (4-6 stiff bonds each, angles with k up to 17,000 near 170 deg) has a normal mode of
64 fs, at the velocity-Verlet limit for 20 fs (pi x dt = 63 fs). Turkesterone, also fused, passes with 98 fs.
`runs/drug_haiku4-20261129/cg_modes.py` computes the modes from an itp and a gro. Not fixed (user decision).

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
- A position term kept by J3 can still have a soft bridge triangle; only a fit at the singular end drops it.
- The harness's own validation fails `em_converged_to_emtol` for every batch-3 and batch-4 model (Fmax 420-2100 after 2000 steps);
  it does not set the status.
- The research step was 69 % of a batch-3 harness run (218-332 s per molecule); 98.8 % of it the ensemble, 82 % the OPLS
  re-minimization. Since the 8 kcal/mol MMFF window (`runs/mmff_window-20261129`) it is 63-108 s for most batch-4
  molecules, but 430-490 s for orlistat and ticagrelor, whose MMFF minima are mostly within the window.
- The bond cap bounds each bond's period, not the coupled network's (asiatic acid, batch 4).
