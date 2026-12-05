# Virtual sites: which rings need them (decision record, 2026-11-28)

## Decision

Virtual sites are built only for rigid groups of **aromatic or all-sp2 rings** (`aabonded.terms.rigid_groups`). Other
rings, including rigid saturated or partly saturated ring systems such as a steroid core, are represented by the
ordinary bonded network that stage 4 fits (stiff bonds, angles and dihedrals), without virtual sites. User decision
2026-11-28, on the evidence below.

## The rules as implemented

| Step | Rule | Code |
|---|---|---|
| R1 | A ring is rigid if all its atoms are aromatic or all are sp2; any other ring is flexible | `terms.py` `rigid_groups` |
| R2 | A ring's beads are every bead with weight on any of its atoms (substituent beads holding one ring atom included) | `terms.py` `rigid_groups` |
| R3 | Rigid rings that share a bead merge into one group | `terms.py` `rigid_groups` |
| R4 | A group of 2-4 real beads becomes constraints (4 beads: two triangles and a planarity improper, the hinge); above 4 it is flagged `rigid_group_above_four_beads` and the build fails | `terms.py` `build_terms`, `cgbuild.py` |
| R5 | So a group above 4 beads needs virtual sites. The mapping step chooses them (`core/vsites.py`): the bead at the centre of a fused system is a site, the other sites come from the hinge search; stage 4 fits the `virtual_sites3` coefficients; the build checks each site's mean distance from the centre of its atoms over the stage-4 ensemble (< 0.05 nm) | `core/vsites.py`, `derive_bonded.py`, `cgbuild.py` |

Every bond, angle and dihedral force constant is capped so that its vibration period stays at 10 or more steps of
20 fs (`terms.py`: `bond_k_cap`, `angle_k_limit`, `dihedral_k_limit`; `TIMESTEP_PS = 0.02`, `MIN_PERIOD_STEPS = 10`).
Caps: T-T 17,765, S-S 26,648, R-R 35,530 kJ/mol/nm2; a mixed pair takes the harmonic mean.

## Evidence: dexamethasone

Dexamethasone (28 heavy atoms) has a fused four-ring steroid core. None of its rings passes R1 (each has 1-6 sp3
atoms), so its core gets no constraints and no virtual sites: 8 of its 10 beads hold core atoms, held together by
13 bonds, 16 angles and 10 harmonic dihedrals. Model: the Haiku run of 2026-11-26
(`runs/drug_trial-20261126/haiku-DEXA-20261127T000426Z/DEXA`).

### 1. The core is rigid in the stage-4 OPLS ensemble

| Measure | Steroid core (dexamethasone) | Naphthalene (naproxen) | Purine (caffeine) |
|---|---|---|---|
| Core heavy-atom RMSD after superposition | mean 0.14 A, max 0.24 A | mean 0.11 A, max 0.20 A | |
| Std of distances between beads holding ring atoms | mean 0.06 A, max 0.12 A | mean 0.08 A, max 0.17 A | mean 0.05 A, max 0.07 A |

Stage 4 found 54 distinct minima for dexamethasone; they differ in the side chains (whole-molecule RMSD up to
0.93 A), never in the core (no ring flip). The core is as rigid as the aromatic cores that do get virtual sites.

All 13 fitted bond force constants exceeded their caps and were set to the cap (for example bond 2-4 at 35,530.6,
the R-R cap). So the model is as stiff as a 20 fs step allows.

### 2. The topology holds the core in a 200 ns MD run (20 fs)

`runs/dexa_md-20261128/dt20`: one dexamethasone in 882 Martini 3 water beads (cubic box 4.74 nm), continued from the
harness's smoke run, 10,000,000 steps of 20 fs, v-rescale 298.15 K, c-rescale 1 bar, CPU only (51,000 ns/day).
Analysis: `runs/dexa_md-20261128/analyse.py`, against the mapped stage-4 ensemble.

| Stability | |
|---|---|
| Run | completed, no warnings |
| Temperature | 298.19 +- 8.2 K |
| Potential energy drift | -1.4 kJ/mol over 200 ns, of -21,800 |

| Core shape (beads 1-8) | MD | OPLS ensemble |
|---|---|---|
| Mean of the 28 bead-pair distances | within 0.01 A of OPLS (max 0.02 A) | |
| Std of those distances | mean 0.11 A, max 0.17 A | mean 0.09 A, max 0.12 A |
| RMSD to an OPLS frame | mean 0.17 A, max 0.36 A; 0.17 A in both halves (no drift) | mean 0.16 A, max 0.30 A |
| The 10 core dihedrals | each within 0.2 deg of its reference, std 1.3-2.5 deg | same means, std 2.3-5.1 deg |

The bonded network keeps the core in its OPLS shape for 200 ns: mean geometry within 0.02 A, distance fluctuations
1.3 times OPLS (median over pairs), dihedral fluctuations smaller than OPLS. Converting such a core to constraints
and virtual sites would bring the standard Martini construction and speed, not stability or shape.

## Limits of the evidence

- **One molecule.** Dexamethasone is the only rigid non-aromatic core tested. A larger or more strained saturated
  system (hopanoids, cages such as adamantane, bridged bicycles) could behave differently.
- **20 fs only.** At 40 fs the same model breaks apart within three steps (`runs/dexa_md-20261128/dt40`,
  `dt40_diag`): its bonds sit at the 20 fs cap, whose vibration period is 10 steps at 20 fs and 5 at 40 fs. A 40 fs
  model would need caps four times lower (`TIMESTEP_PS`) or constraints.
- **One run, one replica.** 200 ns from one start; no multi-replica statistics.
- **Not from the core, but seen in the same run:**
  - angle 2-8-9 (core to side chain) has its potential minimum at 173.3 deg. That is correct: near 180 deg the
    angular volume (sin theta) pushes the average below the minimum, and this potential alone gives the OPLS mean of
    158 deg. In the MD it averages 164.2 deg and reaches 179.9 deg, because the three angles at bead 8 (1-8-9, 2-8-9,
    7-8-9) are fitted independently although they are coupled (correlations -0.61 and +0.76 in OPLS). Not pursued
    (user decision 2026-11-28): unclear whether this belongs to the parameterization or is inherent to
    coarse-graining. A nearly straight angle is safe here only because no dihedral runs through it;
  - the side-chain dihedral 7-8-9-10 keeps its two states but not their balance: MD 74 % / 15 %, OPLS 50 % / 41 %
    (bins -60 to 0 deg and 120 to 180 deg). Not pursued (user decision 2026-11-28), for the same reason.

## Related open items

- **A bead bridging two separate rings** (dasatinib's `15,16,17,18`: thiazole C15-C16, NH linker N17, pyrimidine C18)
  makes R3 merge two rings across a rotatable bond into one group above four beads, which then needs virtual sites.
  First deferred, because such partitions ranked far down for dasatinib; then, on ten more drug-like molecules
  (`runs/drug_mapping2-20261128`), two P1s used one as a virtual site: nilotinib `12,13,14,21` (phenyl-N-imidazole)
  and apixaban `6,9,10,31` (aryl-N-pyrazole), both comfortable, both without a precedent. Resolved by refusing such a
  bead (user decision 2026-11-28): a bead may hold atoms of at most one ring system, rings sharing an atom being one
  system (`partition.ring_systems`, checked in `_bead_ok` for every pool bead and in `issues` for every partition).
- **No fail-safe** for a partition with no passing hinge. None was needed for fused aromatic systems: across
  naproxen, caffeine and carbamazepine, all 117 candidates that need sites pass (79 comfortable, 38 tight).
