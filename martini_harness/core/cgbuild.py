#!/usr/bin/env python3
"""Deterministic bookkeeping of one molecule's build (martini_harness.core).

This file contains NO chemical decisions. Every bead, type, analogue choice,
force constant, evidence class and source is read from the molecule's own
decisions/design.json (authored per molecule by the agent). Bonded terms are not
agent decisions: `bonded` derives them with derive_bonded.py from the SMILES and
the mapping, without MD, in the harness's Python process. This code
otherwise parses SMILES, embeds conformers, runs index queries, writes ITP/GRO/SVG/JSON
records, runs GROMACS and parses its output.

The environment file (the Martini environment.json) is set once with `configure(path)`; run as a module, it
is $MARTINI_ENV. The harness calls the cmd_* functions directly; they raise StageError on failure.

decisions/design.json is written with martini_harness.core.design (one decision per command); `build` records
whether it was (static check design_record_written_by_design_tool).

Subcommands (run as `python -m martini_harness.core.cgbuild` with the chem interpreter):
  input    <moldir> --smiles S --id ID --name NAME [--class C] [--stereo-note N]
           [--aa-topology TOP_OR_ITP [--aa-engine E] [--aa-charge-model M]]
  search   <moldir>
  bonded   <moldir>
  build    <moldir>
  test     <moldir>
  finalize <moldir>
"""
import argparse, datetime, hashlib, json, math, os, shutil, subprocess, sys, time
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()

SCRIPT_DIR = Path(__file__).resolve().parent
from .aabonded.terms import SIZE_MASS, bead_masses  # noqa: E402
from . import derive_bonded  # noqa: E402

# Set by configure(); every path is relative to the folder of environment.json (PROJECT).
ENV_PATH = PROJECT = ENV = GMX = SEED = None
CORE_ITP = SOLV_ITP = IONS_ITP = WATER_GRO = PROD_MDP = TUT_DIR = None
EM_STRAIN_FACTOR = 100   # minimisation ending above 100 x emtol is noted in report.md (information only, not a check)
BOND_SHIFT_FLAG_SIGMA = 1.0    # smoke-test bond mean more than this many sigma = sqrt(kT/k) from b0: flag, never fail
KB_KJ_MOL_K = 0.0083144626
TEST_RETRY_SEEDS = 2     # a failed GROMACS test is run again with random_seed + 1, + 2 before repair (harness test node)
INDEXES = {}   # name -> prepared index file (environment.json `indexes`)
GMX_THREADS = 4


class StageError(Exception):
    """A build stage cannot continue (bad input, failed stage 4, ...). The message says why."""


def configure(env_path, gmx_threads=None):
    """Read the Martini environment.json once. Called by the harness at start-up (or from $MARTINI_ENV when this
    file is run as a module)."""
    global ENV_PATH, PROJECT, ENV, GMX, SEED, CORE_ITP, SOLV_ITP, IONS_ITP, WATER_GRO, PROD_MDP, TUT_DIR, INDEXES
    global GMX_THREADS
    ENV_PATH = Path(env_path).resolve()
    PROJECT = ENV_PATH.parent
    ENV = json.loads(ENV_PATH.read_text())
    GMX = ENV['gromacs_command']
    SEED = ENV['random_seed']
    ff = ENV['force_field']
    CORE_ITP, SOLV_ITP, IONS_ITP = PROJECT / ff['core_itp'], PROJECT / ff['solvent_itp'], PROJECT / ff['ions_itp']
    WATER_GRO, PROD_MDP = PROJECT / ff['solvent_coordinates'], PROJECT / ff['production_mdp']
    TUT_DIR = PROJECT / 'references/original/tutorial/parametrize_new_small_molecule/ENAP-in-water/6_CG-takeCURRENT'
    INDEXES = {k: PROJECT / v for k, v in ENV['indexes'].items()}
    examples.cache_clear()
    method_evidence.cache_clear()
    if gmx_threads:
        GMX_THREADS = int(gmx_threads)
    os.environ.pop('OMP_NUM_THREADS', None)   # GROMACS rejects a mismatch with -ntomp, and every test fails


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def wjson(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def rjson(path):
    return json.loads(Path(path).read_text())


TERM_RULES_SOURCE = [{'path': 'martini_harness/core/aabonded/terms.py', 'locator': 'module rules'},
                     {'path': 'references/original/small-molecules/models/itps/opt-mono/PBEN.itp', 'locator': '[exclusions] 1 4'},
                     {'path': 'references/derived/tutorial-page.txt', 'locator': 'line 278: exclusions between all beads of a stiff molecule'}]


def design_provenance(md):
    """Was decisions/design.json last written by scripts/design.py? Compares its hash with the last entry of
    decisions/design_log.jsonl, which design.py appends after every command."""
    log = md / 'decisions/design_log.jsonl'
    cur = sha256(md / 'decisions/design.json')
    if not log.exists():
        return {'written_by_design_tool': False, 'reason': 'no decisions/design_log.jsonl: design.json was written by hand or by other code'}
    recs = [json.loads(l) for l in open(log) if l.strip()]
    last = recs[-1]['design_sha256'] if recs else None
    return {'written_by_design_tool': last == cur, 'n_commands': len(recs),
            'commands': sorted({r['command'] for r in recs}),
            'reason': None if last == cur else 'design.json changed after the last design.py command'}


def bead_size(t):
    return t[0] if t[0] in 'ST' else 'R'


def core_types():
    types, sec = {}, None
    for line in open(CORE_ITP):
        s = line.split(';')[0].strip()
        if not s:
            continue
        if s.startswith('['):
            sec = s.strip('[] ').lower()
            continue
        if sec == 'atomtypes':
            p = s.split()
            types[p[0]] = float(p[1])
    return types


def run_cmd(moldir, args, cwd, tag, stdin=None):
    """Run a command, keep stdout/stderr files and append to logs/commands.jsonl."""
    logdir = Path(moldir) / 'logs'
    logdir.mkdir(exist_ok=True)
    out = logdir / f'{tag}.stdout'
    err = logdir / f'{tag}.stderr'
    t0 = time.time()
    start = now()
    with open(out, 'w') as fo, open(err, 'w') as fe:
        p = subprocess.run(args, cwd=cwd, stdout=fo, stderr=fe, input=stdin, text=True)
    rec = {'tag': tag, 'args': [str(a) for a in args], 'cwd': str(cwd), 'stdin': stdin,
           'exit_code': p.returncode, 'start_utc': start, 'end_utc': now(),
           'wall_s': round(time.time() - t0, 2),
           'stdout': str(out.relative_to(moldir)), 'stderr': str(err.relative_to(moldir))}
    with open(logdir / 'commands.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return p.returncode, out, err


# ---------------------------------------------------------------- geometry
def dist(a, b):
    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cosv, -1, 1))))


def dihedral(a, b, c, d):
    """IUPAC/GROMACS convention, degrees in (-180, 180]. Checked against a GROMACS improper energy."""
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return float(np.degrees(np.arctan2(np.linalg.norm(b2) * np.dot(b1, n2), np.dot(n1, n2))))


def circ_mean(vals):
    r = np.radians(vals)
    m = math.degrees(math.atan2(np.mean(np.sin(r)), np.mean(np.cos(r))))
    R = math.hypot(np.mean(np.sin(r)), np.mean(np.cos(r)))
    sd = math.degrees(math.sqrt(max(0.0, -2 * math.log(max(R, 1e-12)))))
    return m, sd


def measure(section, funct, pos):
    n = len(pos)
    if section in ('bonds', 'constraints'):
        return dist(*pos)
    if section == 'angles':
        return angle(*pos)
    if section == 'dihedrals':
        return dihedral(*pos)
    raise ValueError(section)


# ---------------------------------------------------------------- input
def supplied_topology(md, a):
    """Flatten the user's OPLS-AA topology into input/aa_topology.top, check it against the SMILES, record it.
    Any OPLS-AA engine and charge method is accepted; the file is used as given in stage 4."""
    from .aabonded.opls import TopologyError, check_supplied_topology, flatten_topology
    src = Path(a.aa_topology).expanduser().resolve()
    dest = md / 'input/aa_topology.top'
    try:
        notes = flatten_topology(src, dest)
        g, _, more = check_supplied_topology(a.smiles, dest)
    except (TopologyError, OSError, KeyError, ValueError, IndexError) as e:
        wjson(md / 'input/aa_topology_failure.json', {'source_path': str(src), 'error': f'{type(e).__name__}: {e}'})
        raise StageError(f'--aa-topology rejected: {type(e).__name__}: {e}')
    return {'file': 'input/aa_topology.top', 'sha256': sha256(dest), 'source_path': str(src), 'source_sha256': sha256(src),
            'engine': a.aa_engine or None, 'charge_model': a.aa_charge_model or None,
            'n_atoms': g.n, 'net_charge_e': round(float(g.charge.sum()), 4), 'notes': notes + more}


def cmd_input(a):
    md = Path(a.moldir)
    (md / 'input').mkdir(parents=True, exist_ok=True)
    mol0 = Chem.MolFromSmiles(a.smiles)
    if mol0 is None:
        raise StageError('SMILES parse failed')
    Chem.SanitizeMol(mol0)
    can = Chem.MolToSmiles(mol0, isomericSmiles=True)
    centres = Chem.FindMolChiralCenters(mol0, includeUnassigned=True, useLegacyImplementation=False)
    dbonds = []
    for b in mol0.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() != Chem.BondStereo.STEREONONE:
            dbonds.append({'atoms_1based': [b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1], 'stereo': str(b.GetStereo())})
    frags = Chem.GetMolFrags(mol0)
    if len(frags) > 1:   # salts, counter-ions, mixtures: out of scope (user decision 2026-11-24)
        raise StageError(f'the SMILES has {len(frags)} disconnected fragments ({a.smiles}); only one connected '
                         f'molecule per run is in scope (no salts, counter-ions or mixtures)')
    aa_top = supplied_topology(md, a) if a.aa_topology else None
    molH = Chem.AddHs(mol0)
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    cids = list(AllChem.EmbedMultipleConfs(molH, numConfs=ENV['max_conformers'], params=params))
    if not cids:
        wjson(md / 'input/embedding_failure.json', {'smiles': a.smiles, 'error': 'embedding failed'})
        raise StageError('embedding failed')
    res = AllChem.MMFFOptimizeMoleculeConfs(molH, maxIters=5000)
    confs = []
    for cid, (nc, e) in zip(cids, res):
        m2 = Chem.Mol(molH, confId=cid)
        mc = Chem.Mol(molH)
        mc.RemoveAllConformers()
        mc.AddConformer(Chem.Conformer(molH.GetConformer(cid)), assignId=True)
        Chem.AssignStereochemistryFrom3D(mc)
        cip = Chem.FindMolChiralCenters(mc, includeUnassigned=True, useLegacyImplementation=False)
        confs.append({'conf_id': int(cid), 'mmff_energy_kcal_mol': round(float(e), 4), 'converged': nc == 0,
                      'cip_from_3d': [[i + 1, c] for i, c in cip]})
    ok = [c for c in confs if c['converged']] or confs
    sel = min(ok, key=lambda c: c['mmff_energy_kcal_mol'])
    sel_id = sel['conf_id']
    # SDF: selected and all conformers (atom order = RDKit order, H appended after heavy atoms)
    w = Chem.SDWriter(str(md / 'input/atomistic.sdf'))
    molH.SetProp('_Name', a.id)
    w.write(molH, confId=sel_id)
    w.close()
    w = Chem.SDWriter(str(md / 'input/conformers.sdf'))
    for c in confs:
        molH.SetProp('_Name', f"{a.id}_conf{c['conf_id']}")
        molH.SetProp('mmff_energy_kcal_mol', str(c['mmff_energy_kcal_mol']))
        w.write(molH, confId=c['conf_id'])
    w.close()
    conf = molH.GetConformer(sel_id)
    atoms = []
    for at in molH.GetAtoms():
        i = at.GetIdx()
        p = conf.GetAtomPosition(i)
        atoms.append({'atom_id': i + 1, 'rdkit_index': i, 'element': at.GetSymbol(),
                      'formal_charge': at.GetFormalCharge(), 'aromatic': at.GetIsAromatic(),
                      'hybridization': str(at.GetHybridization()), 'num_h': at.GetTotalNumHs(),
                      'neighbors': [n.GetIdx() + 1 for n in at.GetNeighbors()],
                      'chiral_tag': str(at.GetChiralTag()),
                      'xyz_nm_selected': [round(p.x / 10, 5), round(p.y / 10, 5), round(p.z / 10, 5)]})
    wjson(md / 'input/atoms.json', {
        'atom_index_base': 1, 'rdkit_index_base': 0, 'conversion': 'rdkit_index = atom_id - 1',
        'coordinate_unit': 'nm (converted from RDKit Angstrom by /10)',
        'selected_conformer_id': sel_id, 'atoms': atoms})
    req = {'molecule_id': a.id, 'name': a.name, 'class': a.cls, 'original_smiles': a.smiles,
           'canonical_isomeric_smiles': can, 'formal_charge': Chem.GetFormalCharge(mol0),
           'formula': rdMolDescriptors.CalcMolFormula(mol0),
           'heavy_atoms': mol0.GetNumHeavyAtoms(), 'disconnected_components': len(frags),
           'stereocentres': [[i + 1, c] for i, c in centres],
           'unspecified_stereocentres': [i + 1 for i, c in centres if c == '?'],
           'double_bond_stereo': dbonds, 'test_set_stereo_note': a.stereo_note,
           'aa_topology': aa_top,
           'overrides': {}, 'environment_json': str(ENV_PATH), 'environment_sha256': sha256(ENV_PATH),
           'config_snapshot': ENV}
    wjson(md / 'input/request.json', req)
    wjson(md / 'input/conformers.json', {
        'method': 'RDKit ETKDGv3 EmbedMultipleConfs + MMFF94 MMFFOptimizeMoleculeConfs(maxIters=5000)',
        'rdkit_version': rdBase.rdkitVersion, 'random_seed': SEED, 'requested': ENV['max_conformers'],
        'embedded': len(cids), 'selected_conformer_id': sel_id,
        'selection_rule': 'lowest MMFF94 energy among converged conformers',
        'note': 'Minimised conformers are not a thermodynamic ensemble.', 'conformers': confs})
    print('input ok', a.id, can, 'confs', len(cids), 'selected', sel_id)


# ---------------------------------------------------------------- search
EXAMPLE_FILES = ('models', 'ff300', 'bible')   # reference mapping/typing examples, one schema (build_index.py)


class Examples(NamedTuple):
    records: dict[str, dict]            # id -> record
    exact: dict[str, list[str]]         # constitution (canonical SMILES, no stereo) -> ids
    tautomers: dict[str, list[str]]     # canonical tautomer -> ids
    fragments: dict[str, list[dict]]    # bead fragment signature -> beads holding it


@cache
def examples() -> Examples:
    """The prepared example records of models.jsonl, ff300.jsonl and bible.jsonl, with lookup tables, loaded once
    per configuration."""
    ex = Examples({}, defaultdict(list), defaultdict(list), defaultdict(list))
    for name in EXAMPLE_FILES:
        for line in INDEXES[name].open(encoding='utf-8'):
            r = json.loads(line)
            ex.records[r['id']] = r
            if r['molecule']['constitution']:
                ex.exact[r['molecule']['constitution']].append(r['id'])
            if r['molecule']['tautomer']:
                ex.tautomers[r['molecule']['tautomer']].append(r['id'])
            for b in r['beads']:
                if b['signature']:
                    ex.fragments[b['signature']].append({'reference_id': r['id'], 'bead': b['name'], 'type': b['type'],
                                                         'name': r['name'], 'mapping_support': r['mapping_support']})
    return ex


@cache
def method_evidence() -> tuple[dict, ...]:
    """Prepared method-evidence records (method_evidence.jsonl): rules, table rows and data tables of the SI."""
    return tuple(json.loads(line) for line in INDEXES['method_evidence'].open(encoding='utf-8'))


def index_files():
    """{relative path: sha256} of the prepared index files, for records and provenance."""
    return {str(p.relative_to(PROJECT)): sha256(p) for p in INDEXES.values()}


if os.environ.get('MARTINI_ENV'):
    configure(os.environ['MARTINI_ENV'], os.environ.get('MARTINI_GMX_THREADS'))


def tautomer_key(mol):
    """Canonical-tautomer SMILES without stereo, so tautomers of one molecule compare equal; None if it fails."""
    try:
        m = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(_TAUT.Canonicalize(m), isomericSmiles=False)
    except Exception:  # noqa: BLE001  (recorded as no tautomer match, exact comparison still applies)
        return None


def cmd_search(a):
    md = Path(a.moldir)
    des = rjson(md / 'decisions/design.json')
    req = rjson(md / 'input/request.json')
    target = Chem.MolFromSmiles(req['original_smiles'])
    tcan = Chem.MolToSmiles(target, isomericSmiles=False)
    ex = examples()
    mols = {rid: Chem.MolFromSmiles(r['molecule']['smiles']) for rid, r in ex.records.items() if r['molecule']['smiles']}
    hits = []
    ann = des['analogue_annotations']
    for q in des['analogue_queries']:
        patt = Chem.MolFromSmarts(q['smarts']) if q.get('smarts') else None
        tags = set(q.get('motif_tags', []))
        for rid, r in ex.records.items():
            m = mols.get(rid)
            matched = []
            if patt is not None and m is not None:
                matched = [[i + 1 for i in t] for t in m.GetSubstructMatches(patt)]
            tag_hit = sorted(tags & set(r['motifs']))
            if matched or tag_hit:
                hits.append({'query': q['name'], 'reference_id': rid, 'name': r['name'],
                             'source_path': r['source']['path'], 'canonical_smiles': r['molecule']['smiles'],
                             'mapping_support': r['mapping_support'],
                             'matched_atoms_1based_in_reference_smiles': matched[:6], 'motif_tags_hit': tag_hit})
    # exposure: same constitution (exact), or the same molecule in another tautomer (RDKit canonical tautomer)
    ttau = tautomer_key(target)
    exposure = list(ex.exact.get(tcan, []))
    tautomer_exposure = [rid for rid in ex.tautomers.get(ttau, []) if rid not in exposure] if ttau else []
    # merge by reference id (one record per reference, listing the queries it matched)
    merged = {}
    for h in hits:
        k = h['reference_id']
        if k not in merged:
            merged[k] = dict(h)
            merged[k]['queries'] = [h['query']]
            del merged[k]['query']
        elif h['query'] not in merged[k]['queries']:
            merged[k]['queries'].append(h['query'])
    out_hits = []
    for k, h in merged.items():
        an = ann.get(k)
        if an:
            h.update({'used': an['used'], 'used_for': an.get('used_for', []), 'reason': an['reason'],
                      'opened': an.get('opened', [])})
        else:
            h.update({'used': False, 'used_for': [], 'reason': des['default_rejection_reason'], 'opened': []})
        out_hits.append(h)
    missing = [k for k in ann if k not in merged]
    wjson(md / 'decisions/analogue_search.json', {
        'schema_version': 1, 'molecule_id': req['molecule_id'], 'run_utc': now(),
        'code_path': 'martini_harness.core.cgbuild search', 'indexes': index_files(),
        'queries': des['analogue_queries'], 'n_hits': len(out_hits),
        'n_used': sum(1 for annotation in ann.values() if annotation['used']),
        'exact_target_matches': exposure, 'tautomer_target_matches': tautomer_exposure,
        'tautomer_method': f'rdMolStandardize.TautomerEnumerator canonical tautomer, no stereo (RDKit {rdBase.rdkitVersion})',
        'reference_exposed': bool(exposure or tautomer_exposure),
        'annotated_but_not_hit_by_queries': [{'reference_id': k, **ann[k]} for k in missing],
        'hits': out_hits})
    print('search ok', req['molecule_id'], 'hits', len(out_hits), 'exposed', exposure, 'tautomer', tautomer_exposure,
          'annot-not-hit', missing)


# ---------------------------------------------------------------- bonded
def cmd_bonded(a):
    """Stage 4 (derive_bonded.derive), in this process. Its output and any traceback go to logs/derive_bonded.*."""
    import contextlib, io, traceback
    md = Path(a.moldir).resolve()
    (md / 'logs').mkdir(exist_ok=True)
    out, err = io.StringIO(), ''
    try:
        with contextlib.redirect_stdout(out):
            derive_bonded.derive(md, ENV_PATH)
    except Exception as e:  # noqa: BLE001  (any failure of stage 4 blocks the model; the record says why)
        err = traceback.format_exc()
        wjson(md / 'decisions/bonded_failure.json', {'error': f'{type(e).__name__}: {e}', 'stderr_tail': err[-1500:]})
    finally:
        (md / 'logs/derive_bonded.stdout').write_text(out.getvalue())
        (md / 'logs/derive_bonded.stderr').write_text(err)
    print(out.getvalue().strip())
    if err:
        raise StageError(f'bonded failed for {md.name}: see logs/derive_bonded.stderr')


# ---------------------------------------------------------------- build
def load_conformers(md):
    sup = Chem.SDMolSupplier(str(md / 'input/conformers.sdf'), removeHs=False)
    mols = [m for m in sup]
    sel = Chem.SDMolSupplier(str(md / 'input/atomistic.sdf'), removeHs=False)[0]
    return mols, sel


def bead_weights(design, mol):
    """Return list of dict atom_idx(0-based)->weight for each bead, H inheriting parent allocation."""
    heavy = {}
    for bi, b in enumerate(design['beads']):
        for aid, wgt in b['members'].items():
            heavy.setdefault(int(aid), {})[bi] = float(wgt)
    out = [dict() for _ in design['beads']]
    excl = set(design.get('hydrogen_excluded_parents', {}).get('atom_ids', []))
    for at in mol.GetAtoms():
        i = at.GetIdx()
        if at.GetAtomicNum() == 1:
            parent = at.GetNeighbors()[0].GetIdx() + 1
            alloc = {} if parent in excl else heavy.get(parent, {})
        else:
            alloc = heavy.get(i + 1, {})
        for bi, wgt in alloc.items():
            out[bi][i] = wgt
    return out, heavy




def bead_size_issue(bead, n, atoms):
    """Why a bead's size letter does not fit its heavy-atom content, or None.
    Rule: 4-1, 3-1 and 2-1 mappings default to R, S and T beads; fully branched fragments take a smaller bead
    (neopentane, 5 atoms, is an R bead); under- and over-mapping are avoided (Souza 2021 SI section C1, p. 36).
    n: heavy atoms in the bead, shared atoms counted by allocation weight; atoms: its RDKit heavy atoms.
    Other allowed exceptions, all seen in the published small-molecule library (90 mapped models, 2026-11-10):
    a ring heteroatom of a five-membered aromatic ring alone in a T bead (THIO, FURA, IMID, PYRR); a compact
    four-atom group in an S bead (CF3 in BZTF, NO2 in NBAPH, branched alkyl in MCYPE); two ring atoms in an S bead
    (MCYPE); iodine or bromine with two carbons in an R bead (IOBZ, IOPHE); an indivisible group with its single
    atoms, 5 atoms at an end of the molecule, in an R bead (DMFD; partition.terminal_group)."""
    t = bead['type']
    size = t[0] if t[0] in 'ST' else 'R'
    ring5_het = (len(atoms) == 1 and atoms[0].GetAtomicNum() != 6 and atoms[0].GetIsAromatic()
                 and atoms[0].IsInRingSize(5))
    if n < 1.5 and not (size == 'T' and ring5_het):
        return f'one heavy atom in a {size} bead: a bead is a fragment of 2-4 heavy atoms, not a lone atom or group label'
    if size == 'T' and n > 2.5:
        return f'{n:g} heavy atoms in a T (2-atom) bead'
    if size == 'S' and n < 2.5 and not all(at.IsInRing() for at in atoms):
        return f'{n:g} heavy atoms in an S (3-atom) bead'
    if size == 'S' and n > 4.5:
        return f'{n:g} heavy atoms in an S (3-atom) bead'
    if size == 'R' and n < 3.5 and not any(at.GetAtomicNum() in (35, 53) for at in atoms):
        return f'{n:g} heavy atoms in an R (4-atom) bead'
    branched = any(sum(nb.GetAtomicNum() > 1 for nb in at.GetNeighbors()) == 4 for at in atoms)
    if not branched and size == 'R' and 4.5 < n < 5.5 and atoms:
        from .partition import terminal_group_bead
        branched = terminal_group_bead(atoms[0].GetOwningMol(), [at.GetIdx() + 1 for at in atoms])
    if size == 'R' and n > (5.5 if branched else 4.5):
        return f'{n:g} heavy atoms in an R (4-atom) bead'
    return None


def cog(weights, xyz):
    idx = np.array(list(weights.keys()))
    w = np.array(list(weights.values()))
    return (xyz[idx] * w[:, None]).sum(0) / w.sum()


def bead_positions(design, weights, xyz):
    pos = []
    for bi, b in enumerate(design['beads']):
        pos.append(cog(weights[bi], xyz))
    pos = np.array(pos)
    mapped = pos.copy()
    for vs in design.get('virtual_sites', []):
        site = vs['site'] - 1
        cons = [c - 1 for c in vs['constructing']]
        if vs['construction'] == 'virtual_sitesn_cog':
            pos[site] = mapped[cons].mean(0)
        elif vs['construction'] == 'virtual_sites3':
            j, k, l = cons
            pos[site] = mapped[j] + vs['a'] * (mapped[k] - mapped[j]) + vs['b'] * (mapped[l] - mapped[j])
        else:
            raise ValueError(vs['construction'])
    return pos, mapped


def cmd_build(a):
    md = Path(a.moldir)
    des = rjson(md / 'decisions/design.json')
    req = rjson(md / 'input/request.json')
    bonded = rjson(md / 'decisions/bonded.json')
    for vs in des.get('virtual_sites', []):
        vs.update(next((x for x in bonded.get('virtual_site_parameters', []) if x['site'] == vs['site']), {}))
    mols, sel = load_conformers(md)
    types = core_types()
    weights, heavy = bead_weights(des, sel)
    nb = len(des['beads'])
    static = []

    def chk(name, ok, detail):
        static.append({'check': name, 'result': 'pass' if ok else 'fail', 'detail': detail})

    # --- static mapping checks
    heavy_ids = [at.GetIdx() + 1 for at in sel.GetAtoms() if at.GetAtomicNum() > 1]
    cover = {h: round(sum(heavy.get(h, {}).values()), 6) for h in heavy_ids}
    chk('heavy_atom_coverage_and_weight_sum', all(abs(v - 1) < 1e-6 for v in cover.values()),
        {str(k): v for k, v in cover.items()})
    conn = {}
    for bi, b in enumerate(des['beads']):
        ids = [int(k) for k in b['members']]
        sub = set(ids)
        seen, stack = {ids[0]}, [ids[0]]
        while stack:
            x = stack.pop()
            for n in sel.GetAtomWithIdx(x - 1).GetNeighbors():
                if n.GetIdx() + 1 in sub and n.GetIdx() + 1 not in seen:
                    seen.add(n.GetIdx() + 1)
                    stack.append(n.GetIdx() + 1)
        conn[b['name']] = len(seen) == len(sub)
    chk('bead_members_connected', all(conn.values()), conn)
    bad_types = [b['type'] for b in des['beads'] if b['type'] not in types]
    chk('bead_types_exist_in_core_itp', not bad_types, {'core_itp': str(CORE_ITP.relative_to(PROJECT)), 'unknown': bad_types})
    netq = sum(b.get('charge_e', 0.0) for b in des['beads'])
    chk('net_charge_matches_formal_charge', abs(netq - req['formal_charge']) < 1e-9,
        {'model_charge_e': netq, 'formal_charge_e': req['formal_charge']})
    # bead size vs heavy atoms: a flag, not a failure; a bead's cited `size_exception` clears it
    size_rec, flagged = {}, []
    for bi, b in enumerate(des['beads']):
        n = round(sum(w.get(bi, 0.0) for w in heavy.values()), 3)
        atoms = [sel.GetAtomWithIdx(h - 1) for h, w in heavy.items() if bi in w]
        issue = bead_size_issue(b, n, atoms)
        size_rec[b['name']] = {'type': b['type'], 'heavy_atoms': n, 'issue': issue,
                               'size_exception': b.get('size_exception')}
        if issue and not b.get('size_exception'):
            flagged.append(b['name'])
    static.append({'check': 'bead_size_matches_heavy_atoms', 'result': 'flag' if flagged else 'pass',
                   'detail': {'flagged': flagged, 'beads': size_rec,
                              'rule': 'T 2, S 3, R 4 heavy atoms (Souza 2021 SI section C1, p. 36); exceptions in cgbuild.bead_size_issue'}})
    prov = design_provenance(md)
    static.append({'check': 'design_record_written_by_design_tool', 'result': 'pass' if prov['written_by_design_tool'] else 'flag',
                   'detail': prov})
    # --- geometry over conformers
    all_pos, all_mapped = [], []
    for m in mols:
        xyz = m.GetConformer().GetPositions() / 10.0
        p, mp = bead_positions(des, weights, xyz)
        all_pos.append(p)
        all_mapped.append(mp)
    selxyz = sel.GetConformer().GetPositions() / 10.0
    selpos, selmapped = bead_positions(des, weights, selxyz)
    # virtual sites against the centres of their own atoms, on the geometry stage 4 fitted them on (the OPLS ensemble,
    # bonded/ensemble_beads.npz); mean over the frames (user decision 2026-11-28; the conformer minima are another
    # force field's geometry and are used only when an old stage-4 record has no ensemble)
    vs_disc = []
    if des.get('virtual_sites'):
        ens_file = md / 'bonded/ensemble_beads.npz'
        if ens_file.exists():
            frames, geometry = np.load(ens_file)['bead_xyz_nm'].astype(float), 'stage-4 ensemble (OPLS), bonded/ensemble_beads.npz'
        else:
            frames, geometry = np.array(all_mapped), 'conformer minima (input/conformers.sdf); no stage-4 ensemble saved'
        for vs in des['virtual_sites']:
            s, cons = vs['site'] - 1, [c - 1 for c in vs['constructing']]
            if vs['construction'] == 'virtual_sitesn_cog':
                built = frames[:, cons].mean(1)
            else:
                j, k, l = cons
                built = frames[:, j] + vs['a'] * (frames[:, k] - frames[:, j]) + vs['b'] * (frames[:, l] - frames[:, j])
            d = np.linalg.norm(built - frames[:, s], axis=1)
            vs_disc.append({'site': vs['site'], 'mean_nm': round(float(d.mean()), 4), 'max_nm': round(float(d.max()), 4),
                            'n_frames': len(frames), 'geometry': geometry})
    # --- masses
    # computed, never taken from design.json: the stage-4 record, or the same rule if it predates it
    if 'masses' in bonded:
        masses = [float(x) for x in bonded['masses']['bead_amu']]
        mass_redistribution = bonded['masses']['virtual_site_redistribution']
    else:
        m_arr, mass_redistribution = bead_masses([b['type'] for b in des['beads']], des.get('virtual_sites', []),
                                                 [[x - 1 for x in g] for g in bonded['rigid_groups']])
        masses = [float(x) for x in m_arr]
    for b, m in zip(des['beads'], masses):
        b['mass_amu'] = m
    ignored = [{'bead': b['name'], 'design_amu': b0['mass_amu'], 'used_amu': m}
               for b, b0, m in zip(des['beads'], rjson(md / 'decisions/design.json')['beads'], masses)
               if b0.get('mass_amu') is not None and abs(float(b0['mass_amu']) - m) > 1e-6]
    std_total = sum(SIZE_MASS[bead_size(b['type'])] for b in des['beads'])
    chk('total_mass_preserved_under_vs_redistribution', abs(sum(masses) - std_total) < 1e-6,
        {'model_total_amu': sum(masses), 'standard_size_total_amu': std_total,
         'virtual_site_redistribution': mass_redistribution, 'design_mass_amu_ignored': ignored})
    # --- terms: all values come from decisions/bonded.json
    params = []
    for t in bonded['terms']:
        rec = dict(t)
        rec['bead_ids'] = rec.pop('beads')
        rec['bead_names'] = [des['beads'][i - 1]['name'] for i in rec['bead_ids']]
        params.append(rec)
    exclusions = bonded['exclusions']
    close = [e['beads'] for e in bonded.get('close_pair_exclusions', [])]
    for i, (x, y) in enumerate(exclusions):
        params.append({'term_id': f'x{i + 1}', 'section': 'exclusions', 'bead_ids': [x, y],
                       'evidence_class': 'ensemble_derived', 'source': TERM_RULES_SOURCE,
                       'reason': 'close pair: mapped distance below the LJ sigma (Souza SI C3 p.44)' if [x, y] in close else 'pair within a rigid group, or a substituent and a rigid-group bead it is not bonded to'})
    params.append({'term_id': 'nrexcl', 'section': 'moleculetype', 'value': bonded['nrexcl'],
                   'evidence_class': 'documented_default',
                   'source': [{'path': 'references/derived/tutorial-page.txt', 'locator': 'line 233: standard exclusion number 1'}]})
    for vs in des.get('virtual_sites', []):
        three = vs['construction'] == 'virtual_sites3'
        params.append({'term_id': f"vs{vs['site']}", 'section': 'virtual_sites3' if three else 'virtual_sitesn', 'site': vs['site'],
                       'function': 1, 'function_meaning': 'in-plane site, coefficients a and b from the ensemble' if three else 'centre of geometry of constructing particles',
                       'a': vs.get('a'), 'b': vs.get('b'),
                       'constructing': vs['constructing'], 'evidence_class': vs['evidence_class'], 'source': vs['source'],
                       'discrepancy_vs_mapped_cog': [d for d in vs_disc if d['site'] == vs['site']]})
    for b, m in zip(des['beads'], masses):
        params.append({'term_id': f"mass_{b['name']}", 'section': 'atoms.mass', 'bead': b['name'], 'mass_amu': m,
                       'evidence_class': 'computed',
                       'rule': 'standard size mass; virtual sites 0, their mass split equally over the real beads of the rigid group (aabonded.terms.bead_masses)',
                       'source': des['mass_policy']['source']})
    # --- static term checks
    keyset, dup = set(), []
    for t in bonded['terms']:
        k = (t['section'], tuple(t['beads']) if t['beads'][0] < t['beads'][-1] else tuple(reversed(t['beads'])), t['function'])
        if k in keyset:
            dup.append(t['term_id'])
        keyset.add(k)
    chk('no_duplicate_terms', not dup, dup)
    # SI C4 p.46: dihedrals i-j-k-l are unstable when angle i-j-k or j-k-l reaches 0/180 deg
    near180 = []
    for d in [t for t in bonded['terms'] if t['section'] == 'dihedrals']:
        q = d['beads']
        for p in [t for t in bonded['terms'] if t['section'] == 'angles']:
            ab = p['beads']
            if (ab in (q[:3], q[1:], q[:3][::-1], q[1:][::-1])) and p['parameters'][0]['value'] > 160:
                near180.append([d['term_id'], p['term_id']])
    chk('no_dihedral_spanning_an_angle_with_theta0_above_160deg (SI C4 p.46)', not near180, near180)
    k_low = [t['term_id'] for t in bonded['terms'] if t['section'] == 'bonds' and t['parameters'][1]['value'] < 700]
    chk('bond_k_not_below_700 (Souza SI C3 p.44)', not k_low, k_low)
    vs_ok = all(d['mean_nm'] < 0.05 for d in vs_disc)
    chk('virtual_site_vs_mapped_mean_distance_below_0.05nm', vs_ok, vs_disc)
    # graph connectivity of the CG model (bonds+constraints+vs)
    adj = {i: set() for i in range(1, nb + 1)}
    for t in bonded['terms']:
        if t['section'] in ('bonds', 'constraints'):
            i, j = t['beads']
            adj[i].add(j)
            adj[j].add(i)
    for vs in des.get('virtual_sites', []):
        for c in vs['constructing']:
            adj[vs['site']].add(c)
            adj[c].add(vs['site'])
    seen, stack = {1}, [1]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    chk('cg_graph_connected', len(seen) == nb, {'reached': sorted(seen), 'n_beads': nb})
    big = [f['beads'] for f in bonded['flags'] if f['flag'] == 'rigid_group_above_four_beads']
    chk('rigid_groups_have_at_most_four_real_beads (Souza SI C4 p.45: use a virtual-site hinge)', not big, big)
    # --- mapping.json
    resname = des['resname']
    beads_out = []
    for bi, b in enumerate(des['beads']):
        vsdef = None
        for vs in des.get('virtual_sites', []):
            if vs['site'] == bi + 1:
                vsdef = {'function': 'virtual_sites3 funct 1' if vs['construction'] == 'virtual_sites3' else 'virtual_sitesn funct 1 (COG)',
                         'constructing': vs['constructing'], 'a': vs.get('a'), 'b': vs.get('b')}
        hmem = sorted(i + 1 for i in weights[bi] if sel.GetAtomWithIdx(i).GetAtomicNum() == 1)
        beads_out.append({'bead_id': bi + 1, 'name': b['name'], 'type': b['type'], 'size': bead_size(b['type']),
                          'charge_e': b.get('charge_e', 0.0), 'mass_amu': masses[bi],
                          'members': [{'atom_id': int(k), 'element': sel.GetAtomWithIdx(int(k) - 1).GetSymbol(),
                                       'allocation_weight': float(v)} for k, v in b['members'].items()],
                          'hydrogen_members': {'atom_ids': hmem, 'convention': 'each H inherits the allocation weight of its bonded heavy atom, except H on atoms listed in hydrogen_excluded_parents'},
                          'virtual_site': vsdef, 'sources': b['sources'], 'rationale': b['rationale'],
                          'evidence_status': b['evidence_status'], 'typing_ladder': b['typing_ladder'],
                          'provisional_type': b['provisional_type'],
                          'cog_selected_conformer_nm': [round(float(x), 4) for x in selmapped[bi]]})
    wjson(md / 'decisions/mapping.json', {
        'schema_version': 1, 'molecule_id': req['molecule_id'], 'atom_index_base': 1,
        'atomistic_structure': 'input/atomistic.sdf', 'atomistic_structure_sha256': sha256(md / 'input/atomistic.sdf'),
        'coordinate_unit': 'nm',
        'coordinate_convention': 'bead position = centre of geometry of member atoms (heavy + H), allocation weights normalised within the bead (Souza SI C3 p.41-42 COG rule); RDKit Angstrom converted to nm by /10',
        'hydrogen_excluded_parents': des.get('hydrogen_excluded_parents'),
        'excluded_hydrogens': sorted(at.GetIdx() + 1 for at in sel.GetAtoms() if at.GetAtomicNum() == 1 and
                                     at.GetNeighbors()[0].GetIdx() + 1 in set(des.get('hydrogen_excluded_parents', {}).get('atom_ids', []))),
        'chosen_candidate': des['chosen_candidate'], 'n_beads': nb, 'net_charge_e': netq,
        'resname': resname, 'beads': beads_out})
    wjson(md / 'decisions/mapping_candidates.json', {
        'schema_version': 1, 'molecule_id': req['molecule_id'], 'candidates': des['mapping_candidates'],
        'chosen': des['chosen_candidate'], 'selection_rationale': des['selection_rationale']})
    wjson(md / 'decisions/parameters.json', {
        'schema_version': 1, 'molecule_id': req['molecule_id'], 'units': {'length': 'nm', 'angle': 'deg', 'energy': 'kJ mol-1'},
        'nrexcl': bonded['nrexcl'], 'terms': params, 'bonded_record': 'decisions/bonded.json'})
    # --- ITP
    L = []
    L.append(f"; {req['name']} ({req['molecule_id']}) Martini 3.0.0 candidate model")
    L.append(f"; SMILES: {req['original_smiles']}  canonical: {req['canonical_isomeric_smiles']}")
    L.append('; Generated by martini_harness: agent mapping and types; bonded terms from an')
    L.append(f"; energy-weighted conformer ensemble, without MD ({bonded['energy_model']['name']}).")
    L.append('; Provenance of every term: decisions/parameters.json. Status: see validation.json. Not physically validated.')
    L.append('')
    L.append('[ moleculetype ]')
    L.append('; molname  nrexcl')
    L.append(f'  {resname}  {bonded["nrexcl"]}')
    L.append('')
    L.append('[ atoms ]')
    L.append('; id type resnr resname atom cgnr charge mass')
    for bi, b in enumerate(des['beads']):
        L.append(f"  {bi+1:<3d} {b['type']:<6s} 1  {resname:<5s} {b['name']:<4s} {bi+1:<3d} {b.get('charge_e',0.0):6.3f} {masses[bi]:6.1f}")
    by = {sec: [t for t in bonded['terms'] if t['section'] == sec] for sec in ('bonds', 'constraints', 'angles', 'dihedrals')}
    val = lambda t, n: next(x['value'] for x in t['parameters'] if x['name'] == n)
    if by['bonds']:
        L += ['', '[ bonds ]', '; i j funct b0(nm) k(kJ/mol/nm2)']
        for t in by['bonds']:
            L.append(f"  {t['beads'][0]} {t['beads'][1]}  1  {val(t, 'b0'):.3f}  {val(t, 'k'):.0f}  ; {t['term_id']} {t['role']}")
    if by['constraints']:
        L += ['', '#ifdef FLEXIBLE', '; flexible variant used only for energy minimisation (define = -DFLEXIBLE)', '[ bonds ]']
        for t in by['constraints']:
            L.append(f"  {t['beads'][0]} {t['beads'][1]}  1  {val(t, 'b0'):.3f}  {t['flexible_variant']['k']}  ; {t['term_id']}")
        L += ['#else', '[ constraints ]', '; i j funct b0(nm)']
        for t in by['constraints']:
            L.append(f"  {t['beads'][0]} {t['beads'][1]}  1  {val(t, 'b0'):.3f}  ; {t['term_id']} {t['role']}")
        L.append('#endif')
    if by['angles']:
        L += ['', '[ angles ]', '; i j k funct theta0(deg) k   (funct 2 = cosine-harmonic, 10 = restricted bending)']
        for t in by['angles']:
            n = t.get('dihedral_angle')
            if n:
                dd = ', '.join(f"{x['kind']} {'-'.join(map(str, x['beads']))}" for x in n['dihedrals'])
                lim = n['reb_barrier_limit_kT']
                if t['function'] == 10:
                    L.append(f"; {t['term_id']}: angle of dihedral {dd}. ReB (funct 10) is used because the fitted cosine-harmonic angle "
                             f"(k {n['k_cosine']:.2f}) reaches the singular {n['singular_end_deg']} deg at {n['barrier_kT']:.2f} kT, below {lim:g} kT")
                elif n.get('k_reb') is None:
                    L.append(f"; {t['term_id']}: angle of dihedral {dd}. Cosine-harmonic; theta0 is at the singular end, so ReB "
                             f"(k sin2 theta0 = 0) does not apply")
                else:
                    L.append(f"; {t['term_id']}: angle of dihedral {dd}. Cosine-harmonic reaches the singular {n['singular_end_deg']} deg at "
                             f"{n['barrier_kT']:.2f} kT (not below {lim:g} kT); if the model is unstable, changing it to ReB "
                             f"(funct 10, same theta0, k {n['k_reb']:.2f} = k sin2 theta0) may improve stability")
            L.append(f"  {' '.join(map(str, t['beads']))}  {t['function']}  {val(t, 'theta0'):.1f}  {val(t, 'k'):.2f}  ; {t['term_id']}")
    if by['dihedrals']:
        L += ['', '[ dihedrals ]', '; i j k l funct phi0(deg) k   (funct 2 = improper); i j k l 9 phi_s k n (Fourier)']
        for t in by['dihedrals']:
            q = ' '.join(map(str, t['beads']))
            if t['function'] == 2:
                L.append(f"  {q}  2  {val(t, 'phi0'):.1f}  {val(t, 'k'):.1f}  ; {t['term_id']} {t['role']}")
            else:
                for x in t['parameters'][::2]:
                    n = x['multiplicity']
                    L.append(f"  {q}  9  {x['value']:.2f}  {val(t, f'k_{n}'):.3f}  {n}  ; {t['term_id']}")
    sites3 = [v for v in des.get('virtual_sites', []) if v['construction'] == 'virtual_sites3']
    sitesn = [v for v in des.get('virtual_sites', []) if v['construction'] != 'virtual_sites3']
    if sites3:
        L += ['', '[ virtual_sites3 ]', '; site j k l funct a b   (r_i = r_j + a r_jk + b r_jl)']
        for vs in sites3:
            L.append(f"  {vs['site']}  {' '.join(map(str, vs['constructing']))}  1  {vs['a']:.4f}  {vs['b']:.4f}")
    if sitesn:
        L += ['', '[ virtual_sitesn ]', '; site funct(1=COG) constructing']
        for vs in sitesn:
            L.append(f"  {vs['site']}  1  {' '.join(map(str, vs['constructing']))}")
    if exclusions:
        L += ['', '[ exclusions ]']
        for x, y in exclusions:
            L.append(f'  {x} {y}')
    (md / 'model').mkdir(exist_ok=True)
    (md / 'model/molecule.itp').write_text('\n'.join(L) + '\n')
    # --- GRO (selected conformer, centred in 4.5 nm box as in tutorial run_1mol_CG_system.sh)
    box = max(4.5, float(np.ptp(selpos, axis=0).max()) + 2 * 1.5)
    c = selpos.mean(0)
    G = [f"{req['name']} CG from selected conformer COG", f'{nb:5d}']
    for bi, b in enumerate(des['beads']):
        x, y, z = selpos[bi] - c + box / 2
        G.append(f"{1:5d}{resname:<5s}{b['name']:>5s}{bi+1:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    G.append(f'{box:10.5f}{box:10.5f}{box:10.5f}')
    (md / 'model/molecule.gro').write_text('\n'.join(G) + '\n')
    # --- drawing
    draw_mapping(md, des, req)
    wjson(md / 'test/static_checks.json', {'checks': static, 'virtual_site_discrepancy': vs_disc})
    nfail = sum(1 for s in static if s['result'] == 'fail')
    print('build ok', req['molecule_id'], 'beads', nb, 'static fails', nfail,
          [s['check'] for s in static if s['result'] == 'fail'],
          'flags', [s['check'] for s in static if s['result'] == 'flag'])


def draw_mapping(md, des, req):
    mol = Chem.MolFromSmiles(req['original_smiles'])
    AllChem.Compute2DCoords(mol)
    palette = [(0.90, 0.38, 0.33), (0.30, 0.60, 0.85), (0.40, 0.75, 0.40), (0.95, 0.70, 0.25),
               (0.65, 0.45, 0.80), (0.35, 0.80, 0.80), (0.85, 0.50, 0.70), (0.60, 0.60, 0.35)]
    hl, cols, radii = [], {}, {}
    for bi, b in enumerate(des['beads']):
        for aid, wgt in b['members'].items():
            i = int(aid) - 1
            prev = mol.GetAtomWithIdx(i).GetPropsAsDict().get('molAtomMapNumber')
            note = mol.GetAtomWithIdx(i).GetProp('atomNote') if mol.GetAtomWithIdx(i).HasProp('atomNote') else ''
            lab = f"{b['name']}" + ('' if float(wgt) == 1 else f"({float(wgt):.2g})")
            mol.GetAtomWithIdx(i).SetProp('atomNote', (note + '/' if note else '') + lab)
            if i not in cols:
                hl.append(i)
                cols[i] = palette[bi % len(palette)]
                radii[i] = 0.45
    for at in mol.GetAtoms():
        at.SetProp('atomLabel', f"{at.GetSymbol()}{at.GetIdx()+1}")
    d = rdMolDraw2D.MolDraw2DSVG(560, 420)
    opts = d.drawOptions()
    opts.annotationFontScale = 0.6
    opts.legendFontSize = 14
    legend = f"{req['molecule_id']}: " + ', '.join(f"{b['name']}={b['type']}" for b in des['beads'])
    d.DrawMolecule(mol, highlightAtoms=hl, highlightAtomColors=cols, highlightAtomRadii=radii, legend=legend)
    d.FinishDrawing()
    (md / 'model/mapping.svg').write_text(d.GetDrawingText())


# ---------------------------------------------------------------- test
def read_mdp(path):
    out = []
    for line in open(path):
        out.append(line.rstrip('\n'))
    return out


def mdp_set(lines, key, value, note):
    norm = lambda s: s.split('=')[0].strip().replace('_', '-').lower()
    k = key.replace('_', '-').lower()
    done = False
    res = []
    for l in lines:
        s = l.split(';')[0]
        if '=' in s and norm(s) == k:
            if value is None:
                res.append(f'; REMOVED ({note}): {l.strip()}')
            else:
                res.append(f'{key:<24s} = {value} ; ADAPTED: {note}')
            done = True
        else:
            res.append(l)
    if not done and value is not None:
        res.append(f'{key:<24s} = {value} ; ADDED: {note}')
    return res


def make_mdps(td, nsteps_smoke, uses_flexible, seed=None):
    adapt = []
    em = read_mdp(TUT_DIR / 'martini_em.mdp')
    emad = [('ns_type', None, 'obsolete option removed in GROMACS 2026 (unknown-option warning)'),
            ('energygrps', None, 'not supported with Verlet/GPU-era GROMACS; no energy groups needed')]
    if not uses_flexible:
        emad.append(('define', None, 'model has no constraints, so no FLEXIBLE macro; GROMACS 2026 grompp warns on unused -D macros'))
    for k, v, n in emad:
        em = mdp_set(em, k, v, n)
        adapt.append({'mdp': 'em.mdp', 'key': k, 'value': v, 'reason': n})
    (td / 'em.mdp').write_text('\n'.join(em) + '\n')
    eq = read_mdp(TUT_DIR / 'martini_eq.mdp')
    eqa = [('ns_type', None, 'obsolete option removed in GROMACS 2026'),
           ('energygrps', None, 'not needed'),
           ('Pcoupl', 'c-rescale', 'Berendsen barostat replaced by stochastic cell rescaling (same as adapted production MDP)'),
           ('ref_t', '298.15', 'environment default_temperature_K'),
           ('gen_vel', 'yes', 'start dynamics from minimised coordinates with Maxwell velocities'),
           ('gen_temp', '298.15', 'environment default_temperature_K'),
           ('gen_seed', str(seed or SEED), 'environment random_seed' if not seed or seed == SEED else
            'retry of a failed test with another seed (harness test node)'),
           ('dt', '0.01', 'stage 1: half the target timestep after minimisation (validation.md: smaller equilibration steps where needed)'),
           ('nsteps', '10000', 'stage 1: 100 ps at 10 fs')]
    eq1 = eq
    for k, v, n in eqa:
        eq1 = mdp_set(eq1, k, v, n)
        adapt.append({'mdp': 'eq1.mdp', 'key': k, 'value': v, 'reason': n})
    (td / 'eq1.mdp').write_text('\n'.join(eq1) + '\n')
    eq2 = eq
    for k, v, n in eqa[:4] + [('gen_vel', 'no', 'continue from stage 1 velocities'),
                               ('continuation', 'yes', 'continue from stage 1 (constraints not re-solved at start)'),
                               ('dt', '0.02', 'stage 2 at target timestep; tutorial value'),
                               ('nsteps', '25000', 'tutorial value (500 ps)')]:
        eq2 = mdp_set(eq2, k, v, n)
        adapt.append({'mdp': 'eq2.mdp', 'key': k, 'value': v, 'reason': n})
    (td / 'eq2.mdp').write_text('\n'.join(eq2) + '\n')
    pr = read_mdp(PROD_MDP)
    for k, v, n in [('nsteps', str(nsteps_smoke), f'smoke test {nsteps_smoke*0.02:.0f} ps at 20 fs'),
                    ('nstxout-compressed', '50', 'write a frame every 1 ps for geometry checks'),
                    ('compressed-x-precision', '1000', 'xtc precision 0.001 nm so constraint deviations are measurable (0.01 nm default rounding exceeds the check tolerance)'),
                    ('nstlog', '500', 'more frequent logging for a short run'),
                    ('nstenergy', '50', 'energy every 1 ps for averages'),
                    ('continuation', 'yes', 'continue from equilibration')]:
        pr = mdp_set(pr, k, v, n)
        adapt.append({'mdp': 'smoke.mdp', 'key': k, 'value': v, 'reason': n})
    (td / 'smoke.mdp').write_text('\n'.join(pr) + '\n')
    return adapt


def count_in(paths, needle):
    n = 0
    for p in paths:
        if Path(p).exists():
            n += Path(p).read_text(errors='replace').count(needle)
    return n


def grompp_notes(errpath):
    txt = Path(errpath).read_text(errors='replace')
    out = []
    for kind in ('NOTE', 'WARNING', 'ERROR'):
        i = 0
        while True:
            j = txt.find(kind + ' ', i)
            if j < 0:
                break
            seg = txt[j:j + 400].split('\n\n')[0]
            if seg.startswith(kind + ' ') and ('\n' in seg or ':' in seg[:20]):
                out.append({'kind': kind, 'text': ' '.join(seg.split())[:400]})
            i = j + 1
    return out


def parse_em(logpath):
    t = Path(logpath).read_text(errors='replace')
    res = {'converged': None, 'fmax': None, 'epot': None, 'steps': None, 'message': None}
    for line in t.splitlines():
        if 'converged to Fmax' in line or 'did not converge' in line or 'converged to machine precision' in line:
            res['message'] = line.strip()
            res['converged'] = ('converged to Fmax' in line)
            try:
                res['steps'] = int(line.split(' in ')[-1].split()[0])
            except Exception:
                pass
        if line.strip().startswith('Potential Energy'):
            res['epot'] = float(line.split('=')[1])
        if line.strip().startswith('Maximum force'):
            res['fmax'] = float(line.split('=')[1].split()[0])
    return res


def read_gro_frames(path, nat):
    frames, box = [], []
    with open(path) as f:
        while True:
            title = f.readline()
            if not title:
                break
            n = int(f.readline())
            xyz = []
            for i in range(n):
                l = f.readline()
                if i < nat:
                    xyz.append([float(l[20:28]), float(l[28:36]), float(l[36:44])])
            box.append([float(x) for x in f.readline().split()[:3]])
            frames.append(np.array(xyz))
    return frames, box


def xvg_avg(path):
    vals = []
    for l in open(path):
        if l[0] in '#@':
            continue
        vals.append([float(x) for x in l.split()])
    a = np.array(vals)
    return a


def cmd_test(a):
    md = Path(a.moldir)
    des = rjson(md / 'decisions/design.json')
    par = rjson(md / 'decisions/parameters.json')
    td = md / 'test'
    if td.exists() and (td / 'execution.json').exists():
        k = 1
        while (md / 'test_attempts' / f'attempt{k}').exists():
            k += 1
        (md / 'test_attempts').mkdir(exist_ok=True)
        shutil.move(str(td), str(md / 'test_attempts' / f'attempt{k}'))
        td.mkdir()
        shutil.copy(md / 'test_attempts' / f'attempt{k}' / 'static_checks.json', td / 'static_checks.json')
    td.mkdir(exist_ok=True)
    nb = len(des['beads'])
    resname = des['resname']
    nsm = int(ENV['smoke_test_duration_ps'] / ENV['target_test_timestep_ps'])
    seed = getattr(a, 'seed', None) or SEED
    adapt = make_mdps(td, nsm, 'FLEXIBLE' in (md / 'model/molecule.itp').read_text(), seed)
    wjson(td / 'mdp_adaptations.json', {'em_source': str((TUT_DIR / 'martini_em.mdp').relative_to(PROJECT)),
                                         'eq_source': str((TUT_DIR / 'martini_eq.mdp').relative_to(PROJECT)),
                                         'smoke_source': str(PROD_MDP.relative_to(PROJECT)), 'adaptations': adapt})
    shutil.copy(md / 'model/molecule.gro', td / 'solute.gro')
    shutil.copy(md / 'model/molecule.itp', td / 'molecule.itp')
    exe = {'steps': [], 'seed': seed}
    box = float((md / 'model/molecule.gro').read_text().splitlines()[-1].split()[0])
    rc, so, se = run_cmd(md, GMX + ['solvate', '-cp', 'solute.gro', '-cs', str(WATER_GRO), '-o', 'solvated.gro',
                                    '-box', str(box), str(box), str(box)], td, 'solvate')
    nW = sum(1 for l in open(td / 'solvated.gro').readlines()[2:-1] if l[5:10].strip() == 'W') if rc == 0 else 0
    top = ['; minimal test system: one solute in Martini 3.0.0 water',
           f'#include "{CORE_ITP}"', f'#include "{SOLV_ITP}"', f'#include "{IONS_ITP}"', '#include "molecule.itp"', '',
           '[ system ]', f'{resname} in Martini water', '', '[ molecules ]', f'{resname}  1', f'W  {nW}']
    (td / 'system.top').write_text('\n'.join(top) + '\n')
    exe['solvate'] = {'exit_code': rc, 'n_water_beads': nW, 'box_nm': box,
                      'solvent_coordinates': str(WATER_GRO.relative_to(PROJECT)), 'solvent_sha256': sha256(WATER_GRO)}
    # counterions: the temporary tpr is only an input to genion and is never simulated
    netq = sum(b.get('charge_e', 0.0) for b in des['beads'])
    start_coords = 'solvated.gro'
    if rc == 0 and abs(netq) > 1e-6:
        r1, _, e1 = run_cmd(md, GMX + ['grompp', '-f', 'em.mdp', '-c', 'solvated.gro', '-p', 'system.top', '-o', 'ions.tpr',
                                       '-po', 'ions_out.mdp', '-maxwarn', '1'], td, 'grompp_ions')
        r2 = 1
        if r1 == 0:
            r2, _, _ = run_cmd(md, GMX + ['genion', '-s', 'ions.tpr', '-o', 'solvated_ions.gro', '-p', 'system.top',
                                          '-pname', 'NA', '-nname', 'CL', '-neutral', '-seed', str(SEED)],
                               td, 'genion', stdin='W\n')
        rc = r1 or r2
        start_coords = 'solvated_ions.gro'
        exe['counterions'] = {'net_charge_e': netq, 'ion_names': ['NA', 'CL'], 'grompp_exit': r1, 'genion_exit': r2,
                              'grompp_maxwarn_note': 'maxwarn 1 only for the non-neutral ions.tpr, which is not run',
                              'ions_itp': str(IONS_ITP.relative_to(PROJECT)), 'ions_itp_sha256': sha256(IONS_ITP)}
    stages = [('em', 'em.mdp', start_coords, None), ('eq1', 'eq1.mdp', 'em.gro', None),
              ('eq2', 'eq2.mdp', 'eq1.gro', 'eq1.cpt'), ('smoke', 'smoke.mdp', 'eq2.gro', 'eq2.cpt')]
    status_ok = rc == 0
    for name, mdp, conf, cpt in stages:
        st = {'stage': name}
        if not status_ok:
            st['result'] = 'not_run'
            exe['steps'].append(st)
            continue
        args = GMX + ['grompp', '-f', mdp, '-c', conf, '-p', 'system.top', '-o', f'{name}.tpr', '-po', f'{name}_out.mdp',
                      '-maxwarn', '0']
        if cpt:
            args += ['-t', cpt]
        rc1, so1, se1 = run_cmd(md, args, td, f'grompp_{name}')
        st['grompp_exit'] = rc1
        st['grompp_messages'] = grompp_notes(se1)
        if rc1 != 0:
            st['result'] = 'fail'
            status_ok = False
            exe['steps'].append(st)
            continue
        rc2, so2, se2 = run_cmd(md, GMX + ['mdrun', '-deffnm', name, '-ntmpi', '1', '-ntomp', str(GMX_THREADS), '-nb', 'cpu', '-pin', 'off'],
                                td, f'mdrun_{name}')
        st['mdrun_exit'] = rc2
        logf = td / f'{name}.log'
        st['lincs_warnings'] = count_in([logf, se2], 'LINCS WARNING')
        st['finished'] = logf.exists() and 'Finished mdrun' in logf.read_text(errors='replace')
        if name == 'em':
            st['em'] = parse_em(logf)
            st['em']['emtol_kJ_mol_nm'] = 10.0
            st['em']['nsteps_limit'] = 2000
        if rc2 != 0 or not st['finished'] or not (td / f'{name}.gro').exists():
            st['result'] = 'fail'
            status_ok = False
        else:
            st['result'] = 'pass'
        exe['steps'].append(st)
    # --- analysis of smoke trajectory
    geo = None
    thermo = None
    if status_ok:
        rc, _, _ = run_cmd(md, GMX + ['trjconv', '-f', 'smoke.xtc', '-s', 'smoke.tpr', '-pbc', 'mol', '-o', 'smoke_frames.gro'],
                           td, 'trjconv_smoke', stdin='0\n')
        frames, _ = read_gro_frames(td / 'smoke_frames.gro', nb)
        geo = []
        for p in par['terms']:
            if p.get('section') not in ('bonds', 'constraints', 'angles', 'dihedrals'):
                continue
            ids = [i - 1 for i in p['bead_ids']]
            vals = [measure(p['section'], p['function'], [f[i] for i in ids]) for f in frames]
            ref = None if p['function'] == 9 else p['parameters'][0]['value']
            if ref is None:
                m, sd = circ_mean(vals)
                dev = None
            elif p['section'] == 'dihedrals':
                m, sd = circ_mean(vals)
                dev = max(abs((v - ref + 180) % 360 - 180) for v in vals)
            else:
                m, sd = float(np.mean(vals)), float(np.std(vals))
                dev = max(abs(v - ref) for v in vals)
            geo.append({'term_id': p['term_id'], 'section': p['section'], 'function': p['function'], 'reference': ref,
                        'mean': round(m, 4), 'sd': round(sd, 4), 'min': round(min(vals), 4), 'max': round(max(vals), 4),
                        'max_abs_dev_from_reference': None if dev is None else round(dev, 4), 'n_frames': len(vals),
                        'ensemble': p['ensemble']})
        finite = all(np.isfinite(f).all() for f in frames)
        thermo = {'finite_coordinates': finite, 'n_frames': len(frames)}
        rc, _, _ = run_cmd(md, GMX + ['energy', '-f', 'smoke.edr', '-o', 'smoke_energy.xvg'], td, 'energy_smoke',
                           stdin='Potential\nTemperature\nPressure\nDensity\n\n')
        if rc == 0:
            arr = xvg_avg(td / 'smoke_energy.xvg')
            names = ['potential_kJ_mol', 'temperature_K', 'pressure_bar', 'density_kg_m3']
            for k, nm in enumerate(names):
                col = arr[:, k + 1]
                thermo[nm] = {'mean': round(float(col.mean()), 3), 'sd': round(float(col.std()), 3),
                              'finite': bool(np.isfinite(col).all())}
    exe['geometry_smoke'] = geo
    exe['thermo_smoke'] = thermo
    wjson(td / 'execution.json', exe)
    print('test', des['resname'], 'ok' if status_ok else 'FAILED', [(s['stage'], s.get('result')) for s in exe['steps']])


# ---------------------------------------------------------------- finalize


def harness_provenance():
    """Version and source tree hash of the martini_harness package (code and prompts, no __pycache__): the code
    that produced this model. Two runs with the same tree hash ran the same code."""
    pkg = SCRIPT_DIR.parent
    from martini_harness import __version__
    h = hashlib.sha256()
    for p in sorted(pkg.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.md', '.json'):
            h.update(str(p.relative_to(pkg)).encode())
            h.update(sha256(p).encode())
    return {'package': 'martini_harness', 'version': __version__, 'source_tree_sha256': h.hexdigest()}


def gmx_version():
    p = subprocess.run(GMX + ['--version'], capture_output=True, text=True)
    for l in (p.stdout + p.stderr).splitlines():
        if l.startswith('GROMACS version'):
            return l.split(':', 1)[1].strip()
    return 'unknown'


def classify(md, des, par, exe, static):
    checks = []
    for s in static['checks']:
        checks.append({'level': 'static', 'check': s['check'], 'result': s['result'], 'evidence': 'test/static_checks.json',
                       'value': s['detail']})
    steps = {s['stage']: s for s in exe.get('steps', [])}
    for st in ('em', 'eq1', 'eq2', 'smoke'):
        s = steps.get(st, {})
        res = s.get('result', 'not_run')
        checks.append({'level': 'execution', 'check': f'{st}_completed', 'result': res if res in ('pass', 'fail') else 'not_run',
                       'evidence': f'test/{st}.log', 'value': {k: s.get(k) for k in ('grompp_exit', 'mdrun_exit', 'finished', 'lincs_warnings')}})
        if s.get('grompp_messages') is not None:
            warn = [m for m in s['grompp_messages'] if m['kind'] in ('WARNING', 'ERROR')]
            checks.append({'level': 'execution', 'check': f'{st}_grompp_no_warnings', 'result': 'pass' if not warn else 'fail',
                           'evidence': f'logs/grompp_{st}.stderr', 'value': s['grompp_messages']})
        if s.get('lincs_warnings') is not None:
            checks.append({'level': 'execution', 'check': f'{st}_no_lincs_warnings', 'result': 'pass' if s['lincs_warnings'] == 0 else 'fail',
                           'evidence': f'test/{st}.log', 'value': s['lincs_warnings']})
    em = steps.get('em', {}).get('em')
    if em:
        checks.append({'level': 'execution', 'check': 'em_converged_to_emtol', 'result': 'pass' if em['converged'] else 'fail',
                       'evidence': 'test/em.log', 'value': em})
    retries = rjson(md / 'test/retries.json') if (md / 'test/retries.json').exists() else None
    if retries and len(retries.get('attempts', [])) > 1:
        checks.append({'level': 'execution', 'check': 'test_passes_with_the_first_seed (marginal stability)',
                       'result': 'flag' if retries.get('passed') else 'fail', 'evidence': 'test/retries.json',
                       'value': [{k: x[k] for k in ('seed', 'stages')} for x in retries['attempts']]})
    geo = exe.get('geometry_smoke')
    if geo:
        cons = [g for g in geo if g['section'] == 'constraints']
        cdev = max([g['max_abs_dev_from_reference'] for g in cons], default=0.0)
        checks.append({'level': 'execution', 'check': 'constraint_max_abs_deviation_below_0.005nm_in_smoke',
                       'result': 'pass' if cdev < 0.005 else 'fail', 'evidence': 'test/execution.json', 'value': cdev})
        # each bond's mean shift from b0 in units of its own width sigma = sqrt(kT/k): the width follows from k, the shift
        # comes from coupling to angles, dihedrals and non-bonded forces. A flag, never a fail: a large shift can be
        # countered by raising k (ORLI b3, 2026-12-07: -0.0245 nm at k 1996, 0.70 sigma)
        kT = KB_KJ_MOL_K * float(ENV.get('default_temperature_K', 298.15))
        kk = {t['term_id']: next((q['value'] for q in t['parameters'] if q['name'] == 'k'), None)
              for t in par['terms'] if t.get('section') == 'bonds'}
        rows = []
        for g in geo:
            if g['section'] != 'bonds':
                continue
            k = kk.get(g['term_id'])
            sig = (kT / k) ** 0.5 if k else None
            dev = g['mean'] - g['reference']
            rows.append({'term_id': g['term_id'], 'shift_nm': round(dev, 4), 'sigma_nm': round(sig, 4) if sig else None,
                         'shift_sigma': round(dev / sig, 2) if sig else None})
        big = [r for r in rows if r['shift_sigma'] is not None and abs(r['shift_sigma']) > BOND_SHIFT_FLAG_SIGMA]
        worst = max((r for r in rows if r['shift_sigma'] is not None), key=lambda r: abs(r['shift_sigma']), default=None)
        checks.append({'level': 'execution', 'check': f'bond_mean_within_{BOND_SHIFT_FLAG_SIGMA:g}sigma_of_b0_in_smoke (sigma = sqrt(kT/k); flag only)',
                       'result': 'flag' if big else 'pass', 'evidence': 'test/execution.json',
                       'value': {'worst': worst, 'flagged': big}})
        dih = [g for g in geo if g['section'] == 'dihedrals' and g['function'] == 2]
        ddev = max([abs((g['mean'] - g['reference'] + 180) % 360 - 180) for g in dih], default=0.0)
        checks.append({'level': 'execution', 'check': 'improper_mean_within_20deg_of_phi0_in_smoke (planarity kept)',
                       'result': 'pass' if ddev < 20 else 'fail', 'evidence': 'test/execution.json', 'value': round(ddev, 2)})
        dih_trip = set()
        for t in par['terms']:
            if t.get('section') == 'dihedrals':
                q = t['bead_ids']
                dih_trip |= {tuple(q[:3]), tuple(q[1:]), tuple(q[:3][::-1]), tuple(q[1:][::-1])}
        ang = [g for g in geo if g['section'] == 'angles']
        risky = [g for g in ang if tuple(next(t['bead_ids'] for t in par['terms'] if t['term_id'] == g['term_id'])) in dih_trip]
        amax = max([g['max'] for g in risky], default=0.0)
        checks.append({'level': 'execution', 'check': 'dihedral_spanning_angles_never_reached_178deg_in_smoke (SI C4 p.46)', 'result': 'pass' if amax < 178 else 'fail',
                       'evidence': 'test/execution.json', 'value': {'max_deg': round(amax, 2), 'n_angles_checked': len(risky),
                                                                    'all_angles_max_deg_info': {g['term_id']: g['max'] for g in ang}}})
    th = exe.get('thermo_smoke')
    if th:
        fin = th['finite_coordinates'] and all(v.get('finite', True) for k, v in th.items() if isinstance(v, dict))
        checks.append({'level': 'execution', 'check': 'finite_energies_and_coordinates_in_smoke', 'result': 'pass' if fin else 'fail',
                       'evidence': 'test/smoke_energy.xvg', 'value': th})
    unresolved = []
    static_fail = [c for c in checks if c['level'] == 'static' and c['result'] == 'fail']
    run_ok = all(steps.get(s, {}).get('result') == 'pass' for s in ('em', 'eq1', 'eq2', 'smoke'))
    pre_ok = steps.get('em', {}).get('grompp_exit') == 0
    hard_exec = [c for c in checks if c['level'] == 'execution' and c['result'] == 'fail'
                 and c['check'] not in ('em_converged_to_emtol',)]
    if unresolved or static_fail:
        status = 'blocked'
    elif run_ok and not hard_exec:
        status = 'execution_checked'
    elif pre_ok:
        status = 'preprocessed'
    else:
        status = 'constructed_unexecuted'
    return checks, status, unresolved


def cmd_finalize(a):
    md = Path(a.moldir)
    des = rjson(md / 'decisions/design.json')
    req = rjson(md / 'input/request.json')
    par = rjson(md / 'decisions/parameters.json')
    mp = rjson(md / 'decisions/mapping.json')
    ana = rjson(md / 'decisions/analogue_search.json')
    bonded = rjson(md / 'decisions/bonded.json')
    static = rjson(md / 'test/static_checks.json')
    exe = rjson(md / 'test/execution.json') if (md / 'test/execution.json').exists() else {}
    checks, status, unresolved = classify(md, des, par, exe, static)
    steps = {s['stage']: s for s in exe.get('steps', [])}
    tested = []
    for st, dt, ns in (('eq1', 0.01, 10000), ('eq2', 0.02, 25000), ('smoke', 0.02, int(ENV['smoke_test_duration_ps'] / 0.02))):
        if steps.get(st, {}).get('result') == 'pass':
            tested.append({'stage': st, 'timestep_ps': dt, 'nsteps': ns, 'duration_ps': round(dt * ns, 1)})
    provisional_types = [b['name'] + ':' + b['type'] for b in mp['beads'] if b['provisional_type']]
    ev = {}
    for p in par['terms']:
        if p.get('section') in ('bonds', 'constraints', 'angles', 'dihedrals'):
            ev.setdefault(p['evidence_class'], []).append(p['term_id'])
    phys = {'observables': [], 'note': 'No physical evaluation (partitioning, density, SASA vs AA) was run in this generation pass. Smoke-test thermodynamic averages are numerical diagnostics only.'}
    if exe.get('thermo_smoke'):
        phys['smoke_diagnostics_not_validation'] = exe['thermo_smoke']
    val = {'schema_version': 1, 'molecule_id': req['molecule_id'], 'status': status,
           'status_definition': 'validation.md: blocked | constructed_unexecuted | preprocessed | execution_checked',
           'checks': checks, 'unresolved_terms': unresolved, 'provisional_types': provisional_types,
           'tested_dynamics': tested, 'outstanding_warnings': [m for s in exe.get('steps', []) for m in s.get('grompp_messages', []) if m['kind'] != 'ERROR'],
           'physical_evaluation': phys}
    wjson(md / 'validation.json', val)
    man = {
        'schema_version': 1, 'molecule_id': req['molecule_id'], 'created_utc': now(),
        'dependencies': {str(p.relative_to(PROJECT)): sha256(p)
                         for p in (CORE_ITP, SOLV_ITP, IONS_ITP, WATER_GRO, PROD_MDP, *INDEXES.values(),
                                   TUT_DIR / 'martini_em.mdp', TUT_DIR / 'martini_eq.mdp')},
        'harness': harness_provenance(),
        'software': {'python': sys.executable, 'python_version': sys.version.split()[0], 'rdkit': rdBase.rdkitVersion,
                     'numpy': np.__version__, 'gromacs': gmx_version(), 'gromacs_command': GMX,
                     'bonded_stage': bonded['software']},
        'model_identifier': des.get('authored_by', 'unknown'),
        'design_provenance': design_provenance(md),
        'seeds': {'conformer_embedding': SEED, 'gen_seed_eq1': SEED},
        'hashes': {'request_json': sha256(md / 'input/request.json'), 'environment_json': sha256(ENV_PATH),
                   **({'aa_topology': req['aa_topology']['sha256']} if req.get('aa_topology') else {}),
                   'design_json': sha256(md / 'decisions/design.json'), 'bonded_json': sha256(md / 'decisions/bonded.json'),
                   'cgbuild_py': sha256(SCRIPT_DIR / 'cgbuild.py'), 'derive_bonded_py': sha256(SCRIPT_DIR / 'derive_bonded.py')},
        'revisions': des.get('revisions', []),
        'runtime': {'commands_wall_s': round(sum(json.loads(l)['wall_s'] for l in open(md / 'logs/commands.jsonl')), 1)
                    if (md / 'logs/commands.jsonl').exists() else None},
        'reproduce': [f"{sys.executable} -m martini_harness.cli replay --id {req['molecule_id']} --name '{req['name']}' "
                      f"--smiles '{req['original_smiles']}'"
                      + (f" --aa-topology {req['aa_topology']['source_path']}" if req.get('aa_topology') else '')
                      + f" --log {os.path.relpath(md / 'decisions/design_log.jsonl', PROJECT)}",
                      'run from customized_harness/ with the same harness source_tree_sha256; the replay re-issues the '
                      'recorded decisions and re-derives everything else'],
        'flags': {'reference_exposed': ana['reference_exposed'], 'reference_exposed_evidence': ana['exact_target_matches'] + ana.get('tautomer_target_matches', []),
                  'assisted_refinement': False, 'comparison_assisted': False, 'automatic_cg_generators_used': False,
                  'pretraining_contamination': 'unknown'},
        'manual_interventions': des.get('manual_interventions', []),
        'unverified_statements': des.get('unverified_statements', []),
    }
    wjson(md / 'manifest.json', man)
    write_report(md, req, des, mp, par, ana, val, man, exe, bonded)
    print('finalize', req['molecule_id'], status, 'provisional', provisional_types)


def fmt_params(p):
    out = []
    for x in p['parameters']:
        out.append(f"{x['name']}={x['value']} {x['unit']}")
    return ', '.join(out)


def write_report(md, req, des, mp, par, ana, val, man, exe, bonded):
    R = []
    R.append(f"# {req['name']} ({req['molecule_id']}) — Martini 3 candidate model")
    R.append('')
    R.append(f"Status: **{val['status']}** (from validation.json). Reference exposure: **{man['flags']['reference_exposed']}**.")
    R.append('')
    R.append(f"- SMILES: `{req['original_smiles']}` (canonical `{req['canonical_isomeric_smiles']}`), formula {req['formula']}, {req['heavy_atoms']} heavy atoms")
    R.append(f"- Net charge: {mp['net_charge_e']} e (formal {req['formal_charge']})")
    R.append(f"- Unspecified stereocentres (atom ids): {req['unspecified_stereocentres'] or 'none'}; double-bond stereo: {req['double_bond_stereo'] or 'none'}")
    R.append(f"- Beads: {mp['n_beads']} ({', '.join(b['name']+'='+b['type'] for b in mp['beads'])}); "
             f"virtual sites: {sum(1 for b in mp['beads'] if b['virtual_site'])}")
    R.append(f"- Provisional types: {', '.join(val['provisional_types']) or 'none'}")
    dp = man.get('design_provenance', {})
    R.append(f"- Decision record written by the design tool: {dp.get('written_by_design_tool')}"
             + (f" ({dp['reason']})" if dp.get('reason') else ''))
    R.append(f"- Unresolved terms: {', '.join(val['unresolved_terms']) or 'none'}")
    used = [ref for ref, annotation in des['analogue_annotations'].items() if annotation['used']]
    R.append(f"- Analogue search: {ana['n_hits']} model hits. References used ({len(used)}): " + (', '.join(used) or 'none'))
    R.append('')
    R.append('## Mapping')
    R.append('')
    R.append(f"Chosen candidate {mp['chosen_candidate']}. Drawing: `model/mapping.svg`.")
    R.append('')
    R.append('| Bead | Type | Atoms (id:weight) | Mass | Ladder rung | Provisional | Rationale |')
    R.append('|---|---|---|---|---|---|---|')
    for b in mp['beads']:
        atoms = ' '.join(f"{m['element']}{m['atom_id']}" + ('' if m['allocation_weight'] == 1 else f":{m['allocation_weight']}") for m in b['members'])
        R.append(f"| {b['name']} | {b['type']} | {atoms} | {b['mass_amu']} | {b['typing_ladder']['rung_used']} | {b['provisional_type']} | {b['rationale']} |")
    R.append('')
    R.append('## Bonded terms')
    R.append('')
    en, em = bonded['ensemble'], bonded['energy_model']
    R.append(f"Derived without agent decisions from {en['n_replicas']} x {en['ps_per_replica']} ps of OPLS-AA/OBC2 MD "
             f"({en['n_frames']} frames{', mirrored' if en['mirrored'] else ''}; mean {en['temperature_mean_K']} K at "
             f"{bonded['temperature_K']} K). Energy model: {em['name']}. Engines tried: "
             + ', '.join(f"{x['engine']} ({x['result']})" for x in em['engines_tried']) + '.')
    R.append(f"Rigid groups: {bonded['rigid_groups'] or 'none'}. Terms considered and dropped: {len(bonded['dropped'])} (reasons in `decisions/bonded.json`).")
    limited = [t for t in bonded['terms'] if t.get('fitted_before_limit') and t['section'] != 'constraints']
    if limited:
        R.append('Terms changed from their fitted value: ' + '; '.join(f"{t['term_id']} ({t['limitations']}, fitted {t['fitted_before_limit']})" for t in limited) + '.')
    for f in bonded['flags']:
        R.append(f"**Flag `{f['flag']}`:** {f.get('note', '')} {({k: v for k, v in f.items() if k not in ('flag', 'note')})}")
    em = next((s.get('em') for s in exe.get('steps', []) if s.get('stage') == 'em'), None) or {}
    if em.get('fmax') is not None and em['fmax'] > EM_STRAIN_FACTOR * em.get('emtol_kJ_mol_nm', 10.0):
        R.append(f"**Note (information only):** energy minimisation ended at Fmax {em['fmax']:.0f} kJ/mol/nm, above "
                 f"{EM_STRAIN_FACTOR:g} x its target of {em.get('emtol_kJ_mol_nm', 10.0):g}: the starting structure is strained. "
                 f"Common for substituted aromatics in the 2026-11-21 benchmark (8 of 26, all passing their tests).")
    R.append('')
    R.append('| Term | Section | Beads | Funct | Parameters | Evidence | Source |')
    R.append('|---|---|---|---|---|---|---|')
    for p in par['terms']:
        if p.get('section') in ('bonds', 'constraints', 'angles', 'dihedrals'):
            src = p['source'] if isinstance(p['source'], str) else '; '.join(f"{s.get('path','')} {s.get('locator','')}".strip() for s in p['source'])
            R.append(f"| {p['term_id']} | {p['section']} | {'-'.join(p['bead_names'])} | {p['function']} | {fmt_params(p)} | {p['evidence_class']} | {src} |")
    R.append('')
    ex = [p for p in par['terms'] if p.get('section') == 'exclusions']
    if ex:
        R.append('Exclusions: ' + '; '.join(f"{'-'.join(map(str, e['bead_ids']))} ({e['evidence_class']})" for e in ex) + f". nrexcl = {par['nrexcl']}.")
    else:
        R.append(f'Exclusions: none beyond nrexcl = {par["nrexcl"]}.')
    R.append('')
    R.append('## Checks')
    R.append('')
    for lvl in ('static', 'execution'):
        cs = [c for c in val['checks'] if c['level'] == lvl]
        R.append(f"**{lvl.capitalize()}** ({sum(1 for c in cs if c['result']=='pass')}/{len(cs)} pass)")
        R.append('')
        for c in cs:
            v = c['value']
            vs = json.dumps(v) if not isinstance(v, (int, float)) else str(v)
            if len(vs) > 160:
                vs = vs[:157] + '...'
            R.append(f"- {c['check']}: {c['result']} — `{vs}`")
        R.append('')
    R.append('Tested dynamics: ' + ('; '.join(f"{t['stage']} {t['duration_ps']} ps at {t['timestep_ps']*1000:.0f} fs" for t in val['tested_dynamics']) or 'none'))
    R.append('')
    R.append('Physical evaluation: ' + val['physical_evaluation']['note'])
    R.append('')
    R.append('## Unverified statements ("agent background knowledge, unverified")')
    R.append('')
    if man['unverified_statements']:
        for u in man['unverified_statements']:
            # design.py note records {'statement', 'label'}
            R.append(f"- {u['statement']} ({u['label']})")
    else:
        R.append('- none')
    R.append('')
    R.append('## Deviations and limitations')
    R.append('')
    for d in des.get('limitations', []):
        R.append(f'- {d}')
    R.append('')
    R.append('Files: `model/molecule.itp`, `model/molecule.gro`, `model/mapping.svg`, `decisions/*.json`, `input/`, `logs/`, `manifest.json`, `validation.json`. After a run that reaches execution_checked, the working folders (`test/`, `sasa/`, `multi_seed/`, `research/`, `harness/`) are removed; their results are in `validation.json` and `manifest.json`.')
    (md / 'report.md').write_text('\n'.join(R) + '\n')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('input')
    p.add_argument('moldir')
    p.add_argument('--smiles', required=True)
    p.add_argument('--id', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--class', dest='cls', default='')
    p.add_argument('--stereo-note', default='')
    p.add_argument('--aa-topology', help='OPLS-AA GROMACS topology (.top, or .itp with [ atomtypes ]) of this molecule')
    p.add_argument('--aa-engine', default='', help='what made the topology, e.g. "opls-ff-lite 0.1.0" (recorded only)')
    p.add_argument('--aa-charge-model', default='', help='charge method of the topology, e.g. "1.14*CM1A-LBCC" (recorded only)')
    for c in ('search', 'bonded', 'build', 'test', 'finalize'):
        q = sp.add_parser(c)
        q.add_argument('moldir')
    a = ap.parse_args()
    if ENV is None:
        sys.exit('cgbuild: set MARTINI_ENV to the environment.json')
    try:
        COMMANDS[a.cmd](a)
    except StageError as e:
        sys.exit(f'cgbuild: {e}')


COMMANDS = {'input': cmd_input, 'search': cmd_search, 'bonded': cmd_bonded, 'build': cmd_build, 'test': cmd_test,
            'finalize': cmd_finalize}


if __name__ == '__main__':
    main()
