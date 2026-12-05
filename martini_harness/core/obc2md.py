"""The stage-4 atomistic ensemble: OPLS-AA + GBSA-OBC2 molecular dynamics in NumPy, batched replicas, multiple time
stepping, no constraints (replaced the D5 harmonic-superposition ensemble on 2026-12-03; docs/obc2md_stage4_design.md).

Physics: the stage-4 energy model (aabonded/energy.py OplsObc2, which agrees with OpenMM to round-off), evaluated for
R replicas at once on coordinates [R, N, 3] (nm, topology order). obc2_ensemble is the entry point: select_starts
(ETKDG + MMFF conformers, re-minimized under the energy model, one state of every slow isomer) and run_md.

Force groups (r-RESPA, Tuckerman 1992):
  fast   bonds, angles, Ryckaert-Bellemans and periodic dihedrals, 1-4 pairs          every inner step (dt_inner)
  slow   Coulomb + Lennard-Jones over all non-excluded pairs, GBSA-OBC2 + ACE         every outer step (n_inner x dt_inner)
No constraints: X-H bonds are the topology's harmonic bonds. Hydrogen mass repartitioning (HMR) moves mass from each
heavy atom onto its hydrogens (h_mass per H, total mass kept); a Langevin thermostat samples the same configurational
(Boltzmann) distribution whatever the masses, and the frames are all that is used, so HMR only slows the fastest
vibrations (N-H from about 9 fs to about 17 fs period at 4 amu, the default; OpenMM's convention).

Integrator, per outer step Dt = n_inner * dt:
  B_slow(Dt/2), then n_inner times [B_fast(dt/2) A(dt/2) O(dt) A(dt/2) B_fast(dt/2)], then B_slow(Dt/2)
B: velocity kick, A: drift, O: Ornstein-Uhlenbeck (Langevin, friction gamma) - BAOAB inside the RESPA impulse
(the scheme of OpenMM's MTSLangevinIntegrator).

Units: nm, ps, amu, kJ/mol (1 kJ/mol/nm / amu = 1 nm/ps^2).
"""
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from .aabonded.energy import ACE_ENERGY, ACE_PROBE, OBC, ONE_4PI_EPS0, OplsObc2


def progress_bar(iterable=None, show=True, **kw):
    """A tqdm bar on stderr, so the user sees that a long step is running (stdout is the tool output). Shown only on
    a terminal; timed with the monotonic clock, because the wall clock can jump (WSL)."""
    bar = tqdm(iterable, file=sys.stderr, leave=False, disable=None if show else True, **kw)
    bar._time = time.monotonic
    bar.start_t = bar.last_print_t = time.monotonic()
    return bar

KB = 0.0083144626  # kJ mol-1 K-1


# ------------------------------------------------------------------ batched geometry ([R, T, 3] -> [R, T])
def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _angles(x, i, j, k):
    u, v = x[:, i] - x[:, j], x[:, k] - x[:, j]
    lu, lv = np.sqrt(_dot(u, u)), np.sqrt(_dot(v, v))
    c = np.clip(_dot(u, v) / (lu * lv), -1.0, 1.0)
    s = np.sqrt(np.maximum(1 - c * c, 1e-24))
    dci = (v / lv[..., None] - c[..., None] * u / lu[..., None]) / lu[..., None]
    dck = (u / lu[..., None] - c[..., None] * v / lv[..., None]) / lv[..., None]
    di, dk = -dci / s[..., None], -dck / s[..., None]
    return np.arccos(c), di, -(di + dk), dk


def _dihedrals(x, i, j, k, l):
    b1, b2, b3 = x[:, j] - x[:, i], x[:, k] - x[:, j], x[:, l] - x[:, k]
    m, n = np.cross(b1, b2), np.cross(b2, b3)
    lb2 = np.sqrt(_dot(b2, b2))
    phi = np.arctan2(lb2 * _dot(b1, n), _dot(m, n))
    di = -(lb2 / _dot(m, m))[..., None] * m
    dl = (lb2 / _dot(n, n))[..., None] * n
    p = (_dot(b1, b2) / lb2 ** 2)[..., None]
    q = (_dot(b3, b2) / lb2 ** 2)[..., None]
    return phi, di, (-p - 1) * di + q * dl, (-q - 1) * dl + p * di, dl


def _incidence(idx, n):
    """[n_atoms, n_terms] one-hot: the gradient of term t on atom idx[t] is gathered with one matmul."""
    S = np.zeros((n, len(idx)))
    S[idx, np.arange(len(idx))] = 1.0
    return S


class BatchedOplsObc2:
    """Energies and gradients of R replicas of one molecule, split into fast and slow force groups.

    Built from an OplsObc2 (its parameters, polar-H LJ included); only the obc2 solvent is supported."""

    def __init__(self, model: OplsObc2, slow_dtype=np.float64):
        if model.solvent != "obc2":
            raise ValueError("BatchedOplsObc2: obc2 model expected")
        self.m, n = model, model.top.n
        self.n = n
        # fast group: per-term incidence matrices
        self.S_b = (_incidence(model.b_i, n), _incidence(model.b_j, n))
        self.S_a = tuple(_incidence(ix, n) for ix in model.a_idx)
        self.S_rb = tuple(_incidence(ix, n) for ix in model.rb_idx) if len(model.rb_c) else None
        self.S_pd = tuple(_incidence(ix, n) for ix in model.pd_idx) if len(model.pd_k) else None
        self.S_p = (_incidence(model.p_i, n), _incidence(model.p_j, n))
        # slow group: dense symmetric pair matrices, zero on excluded pairs and the diagonal
        self.qq, self.A, self.C = (np.zeros((n, n)) for _ in range(3))
        for M, v in ((self.qq, model.nb_qq), (self.A, model.nb_a), (self.C, model.nb_c)):
            M[model.nb_i, model.nb_j] = v
            M[model.nb_j, model.nb_i] = v
        self.eye = np.eye(n)
        self.offf = 1.0 - self.eye
        self.gb_qqo = np.outer(model.q, model.q) * self.offf          # GB pair term: off-diagonal only
        self.gb_orr, self.gb_sr = model.gb_or[:, None], model.gb_sr[None, :]
        self.gb_sr2 = self.gb_sr ** 2
        self.gb_sa = 4 * np.pi * ACE_ENERGY * (model.gb_radius + ACE_PROBE) ** 2 * model.gb_radius ** 6
        # slow-group arrays in slow_dtype (float32 halves the memory traffic of the [R, N, N] arrays)
        self.dt = np.dtype(slow_dtype)
        for k in ("eye", "offf", "qq", "A", "C", "gb_qqo", "gb_orr", "gb_sr", "gb_sr2"):
            setattr(self, k, getattr(self, k).astype(self.dt))
        self.s_or, self.s_rad, self.s_q = (model.gb_or.astype(self.dt), model.gb_radius.astype(self.dt),
                                           model.q.astype(self.dt))
        self.s_pre, self.s_sa = self.dt.type(model.gb_pre), self.gb_sa.astype(self.dt)

    # -------------------------------------------------------------- fast
    def fast(self, x):
        """(energy [R], gradient [R, N, 3]) of bonds, angles, dihedrals and 1-4 pairs."""
        m = self.m
        d = x[:, m.b_i] - x[:, m.b_j]
        r = np.sqrt(_dot(d, d))
        dr = r - m.b_0
        e = 0.5 * (m.b_k * dr * dr).sum(-1)
        f = (m.b_k * dr / r)[..., None] * d
        g = self.S_b[0] @ f - self.S_b[1] @ f
        th, *dth = _angles(x, *m.a_idx)
        w = th - m.a_0
        e += 0.5 * (m.a_k * w * w).sum(-1)
        for S, dd in zip(self.S_a, dth):
            g += S @ ((m.a_k * w)[..., None] * dd)
        if self.S_rb is not None:
            phi, *dphi = _dihedrals(x, *m.rb_idx)
            cpsi = -np.cos(phi)
            powers = cpsi[..., None] ** np.arange(6)
            e += (m.rb_c * powers).sum((-1, -2))
            dV = (m.rb_c[:, 1:] * np.arange(1, 6) * powers[..., :5]).sum(-1) * np.sin(phi)
            for S, dd in zip(self.S_rb, dphi):
                g += S @ (dV[..., None] * dd)
        if self.S_pd is not None:
            phi, *dphi = _dihedrals(x, *m.pd_idx)
            arg = m.pd_n * phi - m.pd_phase
            e += (m.pd_k * (1 + np.cos(arg))).sum(-1)
            dV = -m.pd_k * m.pd_n * np.sin(arg)
            for S, dd in zip(self.S_pd, dphi):
                g += S @ (dV[..., None] * dd)
        d = x[:, m.p_i] - x[:, m.p_j]
        ir2 = 1 / _dot(d, d)
        ir, ir6 = np.sqrt(ir2), ir2 ** 3
        e += (m.p_qq * ir + (m.p_a * ir6 - m.p_c) * ir6).sum(-1)
        f = (-(m.p_qq * ir + 12 * m.p_a * ir6 * ir6 - 6 * m.p_c * ir6) * ir2)[..., None] * d
        g += self.S_p[0] @ f - self.S_p[1] @ f
        return e, g

    # -------------------------------------------------------------- slow
    def slow(self, x):
        """(energy [R], gradient [R, N, 3]) of all-pairs Coulomb + LJ and GBSA-OBC2 + ACE.

        The formulas of aabonded/energy.py (OplsObc2._pairs, born_radii, _gb), batched; every pair term contributes
        to one coefficient matrix c_ij with gradient_i = sum_j c_ij (x_i - x_j), gathered by a single einsum."""
        offf = self.offf
        x = x.astype(self.dt, copy=False)
        d = x[:, :, None, :] - x[:, None, :, :]                       # [R, N, N, 3], d_ij = x_i - x_j
        r2 = _dot(d, d) + self.eye                                     # diagonal 1 (masked out below)
        ir2 = 1 / r2
        ir = np.sqrt(ir2)
        r = r2 * ir
        # Coulomb + LJ (excluded pairs and the diagonal have zero coefficients)
        ir6 = ir2 * ir2 * ir2
        qir, a6 = self.qq * ir, self.A * ir6
        e = 0.5 * (qir + (a6 - self.C) * ir6).sum((-1, -2), dtype=np.float64)
        coef = -(qir + (12 * a6 - 6 * self.C) * ir6) * ir2
        # Born radii
        orr, sr, sr2 = self.gb_orr, self.gb_sr, self.gb_sr2
        U = r + sr
        iU = 1 / U
        D = np.abs(r - sr)
        far = D > orr
        L = np.where(far, D, orr)
        iL = 1 / L
        lg = np.log(L * iU)
        iU2, iL2 = iU * iU, iL * iL
        q1 = r - sr2 * ir
        on = (U > orr) * offf
        I = 0.5 * (iL - iU + 0.25 * q1 * (iU2 - iL2) + 0.5 * lg * ir) * on
        s = np.sign(r - sr) * far
        dI = 0.5 * (-s * iL2 + iU2 + 0.25 * (1 + sr2 * ir2) * (iU2 - iL2) + 0.25 * q1 * (-2 * iU2 * iU + 2 * s * iL2 * iL)
                    + 0.5 * (s * iL - iU) * ir - 0.5 * lg * ir2) * on
        a, b, cc = OBC
        gor, grad_, q = self.s_or, self.s_rad, self.s_q
        psi = I.sum(-1) * gor
        t = np.tanh(a * psi - b * psi ** 2 + cc * psi ** 3)
        B = 1 / (1 / gor - t / grad_)                                  # [R, N]
        dBdr = ((B ** 2 * (1 - t ** 2) * (a - 2 * b * psi + 3 * cc * psi ** 2) / grad_) * gor)[..., None] * dI
        # GB pair and self terms, ACE
        r2o = r2 * offf
        BB = B[:, :, None] * B[:, None, :]
        x4 = r2o / (4 * BB)
        ex = np.exp(-x4)
        ifg = 1 / np.sqrt(r2o + BB * ex)
        pre, qq = self.s_pre, self.gb_qqo
        qf = pre * qq * ifg
        sa = self.s_sa * B ** -6
        e = e.astype(np.float64) + 0.5 * qf.sum((-1, -2), dtype=np.float64) \
            + 0.5 * pre * (q ** 2 / B).sum(-1, dtype=np.float64) + sa.sum(-1, dtype=np.float64)
        qf3 = qf * ifg * ifg
        dEdB = (-0.5 * qf3 * (B[:, None, :] * ex * (1 + x4))).sum(-1) - 0.5 * pre * q ** 2 / B ** 2 - 6 * sa / B
        cij = dEdB[..., None] * dBdr
        coef += -qf3 * (1 - 0.25 * ex) + (cij + cij.transpose(0, 2, 1)) * ir
        return e, np.einsum("rij,rijk->rik", coef, d).astype(np.float64)

    def energy_grad(self, x):
        e1, g1 = self.fast(x)
        e2, g2 = self.slow(x)
        return e1 + e2, g1 + g2


def hmr_masses(top, h_mass=4.0):
    """Masses (amu) with h_mass on every hydrogen, the difference taken from its bonded heavy atom (total kept)."""
    mass = np.array(top.mass, float)
    if not h_mass:
        return mass
    adj = top.neighbours()
    for h in range(top.n):
        if top.z[h] == 1 and len(adj[h]) == 1:
            x = next(iter(adj[h]))
            mass[x] -= h_mass - mass[h]
            mass[h] = h_mass
    if (mass <= 0).any():
        raise ValueError("hydrogen mass repartitioning left a non-positive mass")
    return mass


def run_md(model, x0, temperature, equil_ps, prod_ps, save_ps, seed, dt_inner_ps=0.001, n_inner=4,
           friction_per_ps=1.0, h_mass=4.0, slow_dtype=np.float32, log=None, progress=True):
    """Langevin r-RESPA MD of R replicas.

    progress: a tqdm bar on stderr while the MD runs (shown only on a terminal; stdout is the tool output).

    model: OplsObc2 (obc2); x0: [R, N, 3] start coordinates (nm, topology order), ideally minimized.
    Returns dict(frames [R, F, N, 3] float32 nm, temperature_K [R] mean kinetic temperature over production,
    epot_kj [R, F], info). The frame interval save_ps must be a multiple of the outer step."""
    bm = BatchedOplsObc2(model, slow_dtype)
    rng = np.random.default_rng(seed)
    x = np.array(x0, float)
    R, N = x.shape[:2]
    mass = hmr_masses(model.top, h_mass)
    inv_m = (1 / mass)[None, :, None]
    kT = KB * temperature
    v = rng.standard_normal(x.shape) * np.sqrt(kT / mass)[None, :, None]
    dt, Dt = dt_inner_ps, dt_inner_ps * n_inner
    c1 = np.exp(-friction_per_ps * dt)
    c2 = np.sqrt((1 - c1 * c1) * kT / mass)[None, :, None]
    per_save = int(round(save_ps / Dt))
    if abs(per_save * Dt - save_ps) > 1e-9:
        raise ValueError(f"save_ps {save_ps} is not a multiple of the outer step {Dt}")
    n_equil = int(round(equil_ps / Dt))
    n_frames = int(round(prod_ps / save_ps))
    ndof = 3 * N               # Langevin thermalizes every degree of freedom, centre-of-mass motion included
    _, gf = bm.fast(x)
    es, gs = bm.slow(x)
    frames = np.empty((R, n_frames, N, 3), np.float32)
    epot = np.empty((R, n_frames))
    ke_sum, ke_n = np.zeros(R), 0

    def outer():
        """One outer step; returns (potential energy [R], kinetic energy [R] of the mid-step velocities, after the
        last O update: the BAOAB velocities with the smallest discretization error, as in OpenMM's middle scheme)."""
        nonlocal x, v, gf, gs, es
        v -= 0.5 * Dt * gs * inv_m
        for _ in range(n_inner):
            v -= 0.5 * dt * gf * inv_m
            x += 0.5 * dt * v
            v = c1 * v + c2 * rng.standard_normal(x.shape)
            ke = 0.5 * (mass[None, :] * _dot(v, v)).sum(-1)
            x += 0.5 * dt * v
            ef, gf = bm.fast(x)
            v -= 0.5 * dt * gf * inv_m
        es, gs = bm.slow(x)
        v -= 0.5 * Dt * gs * inv_m
        return ef + es, ke

    bar = progress_bar(total=round((n_equil + n_frames * per_save) * Dt, 3), show=progress,
                       desc=f"AA ensemble MD ({R} replicas)",
                       bar_format="{desc}: {percentage:3.0f}%|{bar}| {n:.1f}/{total:.1f} ps per replica [{elapsed}<{remaining}]")
    try:
        for s in range(n_equil):
            outer()
            bar.update(Dt)
        for f in range(n_frames):
            for s in range(per_save):
                e, ke = outer()
                ke_sum += ke; ke_n += 1
            if not np.isfinite(x).all():
                raise FloatingPointError(f"MD diverged at production frame {f}")
            frames[:, f] = x
            epot[:, f] = e
            bar.update(per_save * Dt)
            if log and (f + 1) % max(1, n_frames // 10) == 0:
                log(f"frame {f + 1}/{n_frames}, T {2 * ke_sum / ke_n / (ndof * KB)}")
    finally:
        bar.close()
    T_mean = 2 * ke_sum / ke_n / (ndof * KB)
    info = dict(engine="obc2md (NumPy r-RESPA Langevin)", replicas=R, temperature_K=temperature, dt_inner_fs=dt * 1000,
                n_inner=n_inner, dt_outer_fs=Dt * 1000, friction_per_ps=friction_per_ps, h_mass_amu=h_mass,
                equil_ps=equil_ps, prod_ps=prod_ps, save_ps=save_ps, n_frames=n_frames, seed=seed,
                constraints="none (flexible X-H bonds)", slow_dtype=np.dtype(slow_dtype).name)
    return dict(frames=frames, temperature_K=T_mean, epot_kj=epot, info=info)


# ------------------------------------------------------------------ starts
# Groups whose isomers do not interconvert in ps-ns MD: amide/ester/thioester/carbamate/urea C(=X)-Y and acyclic C=N, C=C.
# Each is read through one torsion to a heavy atom (states that differ only in an H position do not move the beads).
SLOW_ISOMER_SMARTS = {
    "acyl C(=X)-Y": "[O,S:1]=[CX3:2]-!@[N,O,S:3]-[!#1:4]",
    "acyclic C=N": "[!#1:1]-[CX3:2]=!@[NX2:3]-[!#1:4]",
    "acyclic C=C": "[!#1:1]-[CX3:2]=!@[CX3:3]-[!#1:4]",
}
COMPETING_ISOMER_KCAL = 2.0     # a start in another isomer state within this of the lowest one is flagged


def slow_isomer_torsions(mol_h):
    """[(group, (a, b, c, d))] in RDKit atom indices, one torsion per slow bond (the first match per central bond).

    A bond whose b or c end carries two topologically equivalent heavy substituents (equal canonical rank, e.g. the
    N(CH3)2 of a dimethylamide) has no distinct isomers and is left out."""
    from rdkit import Chem
    rank = list(Chem.CanonicalRankAtoms(mol_h, breakTies=False))

    def symmetric_end(x, other):
        subs = [n.GetIdx() for n in mol_h.GetAtomWithIdx(x).GetNeighbors()
                if n.GetAtomicNum() > 1 and n.GetIdx() != other]
        return len(subs) >= 2 and len({rank[i] for i in subs}) == 1

    out, seen = [], set()
    for name, sm in SLOW_ISOMER_SMARTS.items():
        p = Chem.MolFromSmarts(sm)
        order = [i for _, i in sorted((a.GetAtomMapNum(), a.GetIdx()) for a in p.GetAtoms() if a.GetAtomMapNum())]
        for m in mol_h.GetSubstructMatches(p):
            q = tuple(m[i] for i in order)
            if frozenset(q[1:3]) in seen:
                continue
            seen.add(frozenset(q[1:3]))
            if not (symmetric_end(q[1], q[2]) or symmetric_end(q[2], q[1])):
                out.append((name, q))
    return out


def _torsion_cis(x, q):
    b1, b2, b3 = x[q[1]] - x[q[0]], x[q[2]] - x[q[1]], x[q[3]] - x[q[2]]
    m, n = np.cross(b1, b2), np.cross(b2, b3)
    return bool(abs(np.degrees(np.arctan2(np.linalg.norm(b2) * b1 @ n, m @ n))) < 90)


def select_starts(smiles, energy, n=8, seed=20261203, n_embed=50, pool=12, rms_dup_A=0.5, progress=True):
    """n start conformers for MD: low OPLS/OBC2 energy, one state of every slow isomer.

    ETKDGv3 (n_embed, seed) + MMFF94 minimization; duplicates (heavy-atom RMSD < rms_dup_A) removed; the pool
    lowest-MMFF conformers are re-minimized with `energy` (aabonded.energy.NumpyEnergy: OPLS/OBC2, Angstrom and
    kcal/mol, RDKit order). The slow-isomer state (slow_isomer_torsions, cis/trans) of the lowest-energy minimum is
    kept; of the minima in that state, the n lowest distinct ones (energy apart by > 1e-3 kcal/mol) are the starts,
    reused in turn if fewer. Returns (x [n, N, 3] Angstrom, RDKit order, record dict with energies and flags)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3(); p.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol, n_embed, p))
    if not cids:
        raise RuntimeError(f"ETKDG failed for {smiles}")
    e_mmff = {c: r[1] for c, r in zip(cids, AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=5000))}
    heavy = Chem.RemoveHs(mol)
    uniq = []
    for c in sorted(cids, key=e_mmff.get):
        if all(rdMolAlign.GetBestRMS(heavy, heavy, prbId=c, refId=u) >= rms_dup_A for u in uniq):
            uniq.append(c)
        if len(uniq) == pool:
            break
    tors = slow_isomer_torsions(mol)
    mins = []
    for c in progress_bar(uniq, show=progress, desc="AA ensemble starts (OPLS/OBC2 minimization)", unit="conformer"):
        x = energy.minimize(mol.GetConformer(c).GetPositions())
        mins.append(dict(x=x, e=float(energy.energy(x)), state=tuple(_torsion_cis(x, q) for _, q in tors)))
    mins.sort(key=lambda m: m["e"])
    ref = mins[0]["state"]
    same, starts = [m for m in mins if m["state"] == ref], []
    for m in same:
        if all(abs(m["e"] - s["e"]) > 1e-3 for s in starts):
            starts.append(m)
        if len(starts) == n:
            break
    picked = [starts[k % len(starts)] for k in range(n)]
    e0 = mins[0]["e"]
    competing = sorted({m["state"] for m in mins if m["state"] != ref and m["e"] - e0 < COMPETING_ISOMER_KCAL})
    rec = dict(n_embed=len(cids), n_pool=len(uniq), n_same_state=len(same), n_distinct_starts=len(starts),
               slow_torsions=[dict(group=g, atoms=[a + 1 for a in q], cis=c) for (g, q), c in zip(tors, ref)],
               start_energies_kcal_mol=[round(m["e"] - e0, 3) for m in picked],
               competing_isomer_states=[[dict(atoms=[a + 1 for a in q], cis=c) for (_, q), c in zip(tors, st)]
                                        for st in competing],
               lowest_competing_kcal_mol=min((round(m["e"] - e0, 3) for m in mins if m["state"] in competing),
                                             default=None))
    return np.array([m["x"] for m in picked]), rec


def is_achiral(mol_h):
    """True if the molecule is its own mirror image (canonical SMILES unchanged by inverting every tetrahedral centre)."""
    from rdkit import Chem
    m = Chem.RemoveHs(mol_h)
    mirror = Chem.Mol(m)
    flip = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW}
    for a in mirror.GetAtoms():
        if a.GetChiralTag() in flip:
            a.SetChiralTag(flip[a.GetChiralTag()])
    return Chem.MolToSmiles(m) == Chem.MolToSmiles(mirror)


@dataclass
class MDEnsemble:
    xyz_nm: np.ndarray            # [n_frames, n_atoms, 3], RDKit AddHs atom order
    weights: np.ndarray           # [n_frames], uniform, sum 1
    atoms: list                   # element symbols, RDKit order
    info: dict = field(default_factory=dict)


def obc2_ensemble(smiles, model, perm, temperature, seed, n_replicas=8, prod_ps_total=500.0, save_ps=0.5,
                  equil_ps=0.0, start_n_embed=50, start_pool=12, mirror=True, **md):
    """The stage-4 ensemble: select_starts + run_md, frames pooled with equal weight.

    model: OplsObc2 (obc2); perm[i] = RDKit index of topology atom i; md: run_md settings (dt_inner_ps, n_inner,
    h_mass, friction_per_ps, slow_dtype). For an achiral molecule every frame is also added mirrored (z -> -z), so
    dihedral distributions are exactly symmetric (as the D5 ensemble was). Raises FloatingPointError if the MD
    diverges."""
    from rdkit import Chem
    from .aabonded.energy import NumpyEnergy
    perm = np.asarray(perm, int)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    energy = NumpyEnergy(model, perm, "OPLS-AA + GBSA-OBC2 (obc2md starts)")
    x_rd, starts = select_starts(smiles, energy, n=n_replicas, seed=seed, n_embed=start_n_embed, pool=start_pool,
                                 progress=md.get("progress", True))
    out = run_md(model, x_rd[:, perm] / 10.0, temperature, equil_ps=equil_ps, prod_ps=prod_ps_total / n_replicas,
                 save_ps=save_ps, seed=seed, **md)
    fr = out["frames"].reshape(-1, model.top.n, 3).astype(float)
    xyz = np.empty_like(fr)
    xyz[:, perm] = fr                                      # topology order -> RDKit order
    achiral = is_achiral(mol)
    mirrored = bool(mirror and achiral)
    if mirrored:
        xyz = np.concatenate([xyz, xyz * np.array([1.0, 1.0, -1.0])])
    T = out["temperature_K"]
    info = dict(out["info"], n_replicas=n_replicas, prod_ps_total=prod_ps_total, ps_per_replica=prod_ps_total / n_replicas,
                n_frames=len(xyz), achiral=achiral, mirrored=mirrored,
                temperature_per_replica_K=[round(float(t), 2) for t in T], temperature_mean_K=round(float(T.mean()), 2),
                starts=starts)
    return MDEnsemble(xyz_nm=xyz, weights=np.full(len(xyz), 1.0 / len(xyz)),
                      atoms=[a.GetSymbol() for a in mol.GetAtoms()], info=info)
