"""Virtual sites for rigid groups above four real beads: the design (which beads become sites, built from which
beads) is chosen in the mapping step; the parameters are fitted in stage 4 (user decision 2026-11-28).

A rigid group (aabonded.terms.rigid_groups: the beads holding atoms of aromatic or all-sp2 rings, fused rings merged)
keeps at most four real beads; the others become virtual sites built from them (Souza SI C4 p.45, the hinge of the
published polycyclics NAPH, ANTH, TECE, CAFF).

Design, for each partition (`plans(md, partitions)`):
1. Interior beads are virtual sites. A ring bead (a bead holding an atom of a fused ring system) is interior when its
   centre lies inside the convex hull of the other ring beads' centres, at least INTERIOR_TOL_NM from its edge, in
   the best-fit plane of the system (majority over INTERIOR_FRAMES frames). This is the central bead of every
   published polycyclic: NAPH 4,9; ANTH 5,12; TECE 6,15; CAFF R5. For two fused rings it is the bead of the two
   fusion atoms.
2. Every choice of four real beads among the other beads of the group (the hinge) is tried; each other bead is placed
   by the better of `virtual_sitesn_cog` (centre of 2-4 hinge beads) and `virtual_sites3` (r_i = r_j + a r_jk + b r_jl
   on three hinge beads, (a, b) by least squares). The hinge whose worst site is closest wins; no rule ranks rim
   beads, the distance decides.
3. Distance = mean over the frames of the distance between a site and the centre of its own atoms. All geometry is
   the stage-4 OPLS ensemble (sasa_check.research_ensemble: the frames stage 4 builds, same seed), the same geometry
   stage 4 fits (a, b) on (derive_bonded.virtual_site_parameters) and the build checks
   (`virtual_site_vs_mapped_mean_distance_below_0.05nm`). The conformers of input/conformers.sdf are not used.

Rank of a partition (partition.assemble, after exactness): 0 when no group needs sites, or every fused ring system
with more than four ring beads has an interior bead; 1 when one has none (naproxen's perimeter pairing);
then the band of the worst site: 'comfortable' below COMFORTABLE_NM, 'tight' below LIMIT_NM, 'fails'.
The fail-safe for 'fails' is not designed yet (user decision 2026-11-28): such a partition only ranks lower.
A partition whose plan cannot be computed is marked 'error' and ranks after all of them; the others keep their plans.
"""
from itertools import combinations
from pathlib import Path

import numpy as np

LIMIT_NM = 0.05          # cgbuild: virtual_site_vs_mapped_mean_distance_below_0.05nm
COMFORTABLE_NM = 0.025   # half the limit (user decision 2026-11-28)
INTERIOR_TOL_NM = 0.02   # a bead on the hull edge is not interior
INTERIOR_FRAMES = 21     # frames voted on for the interior test (thermal noise)
SOURCE = {'path': 'references/derived/souza2021-si.txt',
          'locator': 'section C4 p.45-46: four real hinge beads, the central bead and other ring beads as virtual '
                     'sites; design chosen by the pipeline (core/vsites.py), parameters fitted in stage 4'}


def band(worst):
    if worst is None:
        return 'none'
    return 'comfortable' if worst < COMFORTABLE_NM else 'tight' if worst < LIMIT_NM else 'fails'


def fused_ring_systems(mol):
    """Atom-index sets (0-based) of fused ring systems: rings sharing a bond merged until none do; spiro rings stay
    apart; single rings are left out."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    systems = [set(r) for r in rings]
    merged = True
    while merged:
        merged = False
        for a, b in combinations(range(len(systems)), 2):
            if len(systems[a] & systems[b]) >= 2:
                systems[a] |= systems.pop(b)
                merged = True
                break
    return [s for s in systems if sum(1 for r in rings if r <= s) >= 2]


def interior_beads(E, M, system):
    """(ring beads, interior beads) of one fused ring system, 0-based; interior by majority over INTERIOR_FRAMES
    frames. E: bead centres [F, nb, 3]; M: mapping matrix [nb, atoms] (for which beads hold system atoms)."""
    from scipy.spatial import ConvexHull, QhullError
    ring = [k for k in range(M.shape[0]) if M[k, sorted(system)].sum() > 0]
    if len(ring) < 4:
        return ring, []
    votes = {k: 0 for k in ring}
    frames = np.linspace(0, len(E) - 1, min(INTERIOR_FRAMES, len(E))).astype(int)
    for f in frames:
        P = E[f, ring]
        origin = P.mean(0)
        axes = np.linalg.svd(P - origin)[2][:2]
        flat = (P - origin) @ axes.T
        for n, k in enumerate(ring):
            try:
                hull = ConvexHull(np.delete(flat, n, axis=0))
            except QhullError:       # the other centres are collinear: no area, so nothing lies inside it
                continue
            if np.all(hull.equations[:, :2] @ flat[n] + hull.equations[:, 2] < -INTERIOR_TOL_NM):
                votes[k] += 1
    return ring, [k for k in ring if votes[k] * 2 > len(frames)]


def _group_plan(E, g, forced):
    """Best hinge of one rigid group with the `forced` beads as sites. E: bead centres [F, nb, 3]. Returns
    (worst mean distance, [(site, construction, constructing, mean distance)]), beads 0-based; None if fewer than
    four beads are left for the hinge."""
    free = [x for x in g if x not in forced]
    if len(free) < 4:
        return None
    dist = lambda i, P: float(np.linalg.norm(E[:, i] - P, axis=1).mean())               # noqa: E731
    cog, v3 = {}, {}

    def cog_d(i, s):
        if (i, s) not in cog:
            cog[(i, s)] = dist(i, E[:, list(s)].mean(1))
        return cog[(i, s)]

    def v3_d(i, j, k, l):
        if (i, j, k, l) not in v3:
            A = np.stack([E[:, k] - E[:, j], E[:, l] - E[:, j]], -1).reshape(-1, 2)
            (a, b), *_ = np.linalg.lstsq(A, (E[:, i] - E[:, j]).reshape(-1), rcond=None)
            v3[(i, j, k, l)] = dist(i, E[:, j] + a * (E[:, k] - E[:, j]) + b * (E[:, l] - E[:, j]))
        return v3[(i, j, k, l)]

    best = None
    for real in combinations(free, 4):
        sites = []
        for i in (x for x in g if x not in real):
            opts = [(cog_d(i, s), 0, 'virtual_sitesn_cog', list(s)) for n in (2, 3, 4) for s in combinations(real, n)]
            opts += [(v3_d(i, j, k, l), 1, 'virtual_sites3', [j, k, l])
                     for j in real for k, l in combinations([x for x in real if x != j], 2)]
            d, _, how, cons = min(opts)                      # ties: the centre of geometry
            sites.append((i, how, cons, d))
        key = (max(s[3] for s in sites), sum(s[3] for s in sites))
        if best is None or key < best[0]:
            best = (key, sites)
    return best[0][0], best[1]


def plans(md, partitions):
    """[{rank, worst_nm, band, interior, no_interior, sites}] per partition; `sites` are design.json virtual-site
    entries (1-based beads in the partition's bead order). Uses the research ensemble (made here if missing)."""
    from .derive_bonded import mapping_matrix
    from .aabonded.terms import rigid_groups
    from .sasa_check import research_ensemble
    mol_h, frames = research_ensemble(Path(md))
    systems = fused_ring_systems(mol_h)
    out = []
    for beads in partitions:
        try:
            out.append(_plan(beads, mol_h, frames, systems, mapping_matrix, rigid_groups))
        except Exception as e:  # noqa: BLE001  (one partition's failure is that partition's, not the batch's)
            out.append({'rank': (2, 3), 'error': f'{type(e).__name__}: {str(e)[:200]}', 'worst_nm': None,
                        'band': 'error', 'interior': [], 'no_interior': False, 'sites': []})
    return out


def _plan(beads, mol_h, frames, systems, mapping_matrix, rigid_groups):
    """The plan of one partition (see `plans`). A partition whose plan raises gets rank (2, 3) in `plans`: after
    every computed one, 'fails' included."""
    des = {'beads': [{'members': {str(i): w for i, w in b.items()}} for b in beads]}
    M = mapping_matrix(des, mol_h)
    big = [g for g in rigid_groups(mol_h, M, np.zeros(len(beads), bool)) if len(g) > 4]
    if not big:
        return {'rank': (0, 0), 'worst_nm': None, 'band': 'none', 'interior': [], 'no_interior': False, 'sites': []}
    E = np.einsum('ba,fai->fbi', M, frames)
    worst, sites, interior, missing = 0.0, [], [], False
    for g in big:
        inner = []
        for s in systems:
            ring, found = interior_beads(E, M, s)
            if set(ring) & set(g):
                found = [k for k in found if k in g]
                missing |= len(ring) > 4 and not found     # four ring beads can be the hinge themselves
                inner += found
        plan = _group_plan(E, g, inner)
        if plan is None:                     # too many interior beads to leave a hinge of four
            worst = float('inf')
            continue
        worst = max(worst, plan[0])
        sites += plan[1]
        interior += inner
    b = band(worst) if worst != float('inf') else 'fails'
    return {'rank': (int(missing), {'comfortable': 0, 'tight': 1}.get(b, 2)),
            'worst_nm': None if worst == float('inf') else round(worst, 4), 'band': b,
            'interior': sorted(k + 1 for k in interior), 'no_interior': missing,
            'sites': [{'site': i + 1, 'construction': how, 'constructing': [c + 1 for c in cons],
                       'evidence_class': 'computed', 'source': SOURCE, 'search_distance_nm': round(d, 4)}
                      for i, how, cons, d in sorted(sites)]}
