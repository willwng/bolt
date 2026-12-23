"""
The static description of a model's muscles that the fused muscle kernel is generated from: the function-based paths,
grouped by the (dimension, order) of their polynomial, with their coordinates and coefficients, the force entries (a
function path's coordinates) sorted by coordinate, the point paths (PointPathSpec), and the order the contraction runs
over the muscles in. The polynomials are emitted as CUDA with the terms and operations of
bolt/tools/generate_polynomial_evaluator.py's Warp functions. The muscle parameters are copied from the Model's
muscle_metadata into the module's memory when the pipeline is built (bolt_muscle_params, pipeline.py); the polynomial
coefficients are baked into the kernel (the Model's when the pipeline is built), and so is the point paths' topology
(their sites' bodies, the conditional and moving points' coordinates), but not their sites' locations and ranges.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from bolt.tools.generate_polynomial_evaluator import polynomial_exponents
from bolt.types import ActivationType
from bolt.types import ContractionType

from . import skeleton_spec

SPLIT_WORLDS_PER_SM = 8
WORLDS_PER_BLOCK = 4  # at most: fewer when a world's shared memory (_shared_bytes) would exceed SHARED_BUDGET
SHARED_BUDGET = 40 * 1024  # bytes of shared memory per block (the kernel static_asserts the 48 KiB limit)


@dataclasses.dataclass(frozen=True)
class PointPathSpec:
    """
    The point paths (muscle_pt_group) in the order of the kernel's lanes, and their sites by a local index: the paths'
    sites, path by path (each path's sites are consecutive sites of the Model)
    """
    muscles: tuple = ()  # the point-path muscles, the most sites first (so a round of 32 paths hardly diverges)
    site0: tuple = ()  # per path: its first site
    loc0: tuple = ()  # per path: its first site's local index
    num: tuple = ()  # per path: its number of sites
    site_id: tuple = ()  # per local site: its site
    site_body: tuple = ()  # per local site: its body
    site_cond: tuple = ()  # per local site: a conditional point's coordinate (qpos address), else -1
    site_mov: tuple = ()  # per local site: a moving point's index, else -1
    mov_fn: tuple = ()  # per moving point: its three location functions
    mov_q: tuple = ()  # per moving point: their coordinates (qpos addresses)
    # The local sites by body, in site order, in chunks of at most chunk_size sites of one body (the bodies' forces sum
    # each chunk on a lane, then each body's chunks)
    body_sites: tuple = ()
    chunk_size: int = 0
    chunk_adr: tuple = ()  # nchunk + 1 offsets into body_sites
    chunk_body: tuple = ()  # per chunk: its body
    body_chunk_adr: tuple = ()  # nbody + 1 offsets into the chunks
    qm_adr: tuple = ()  # nq + 1 offsets into qm_entry
    qm_entry: tuple = ()  # the moving points' generalized force entries (3 moving point + axis) by coordinate
    # The moment arms' tree: per body its mobilizer, and per path and body (subtree: a row of nbody per path) the path's
    # sites on the body's subtree, bit i for its i-th site
    nbody: int = 0
    nv: int = 0
    nfunctions: int = 0
    mob_type: tuple = ()
    qadr: tuple = ()
    dadr: tuple = ()
    ndof: tuple = ()
    subtree: tuple = ()
    # The coordinate couplers the moment arms are coupled on (their functions: the last ones)
    coupler_indep_qpos: tuple = ()
    coupler_dep_qpos: tuple = ()


@dataclasses.dataclass(frozen=True)
class MuscleSpec:
    nmuscle: int
    nq: int
    activation_dgf: bool
    groups: tuple  # ((dimension, order, (muscle ids...)), ...)
    qpos_adr: tuple  # per muscle: its function path's coordinates
    coeffs: tuple  # per group: its coefficients, term t of its k-th muscle at t * len(muscles) + k
    entry_pos: tuple  # per muscle: the positions of its force entries in the coordinate-sorted list
    qf_adr: tuple  # nq + 1 offsets into the coordinate-sorted force entries
    qf_muscle: tuple  # per coordinate-sorted force entry: its muscle
    order: tuple  # the muscles in the order the dynamics pass contracts them: the elastic tendons first
    pt: PointPathSpec = PointPathSpec()
    worlds_per_block: int = WORLDS_PER_BLOCK
    split_limit: int = 0  # -1 for always, 0 for never, otherwise the active world threshold

    def key(self) -> str:
        return hashlib.sha256(repr(self).encode()).hexdigest()[:16]


def check_supported(m, d) -> list[str]:
    """ The features of the model the fused muscle kernel doesn't support (empty: supported) """
    out = []
    if not d.qpos.device.is_cuda:
        out.append("CPU device")
    if not m.nmuscle:
        out.append("no muscles")
    if m.opt.contraction_type != ContractionType.DGF:
        out.append(f"contraction {ContractionType(m.opt.contraction_type).name} (only DGF)")
    if m.opt.activation_type not in (ActivationType.DGF, ActivationType.MILLARD):
        out.append(f"activation {m.opt.activation_type}")
    if m.muscle_wrap_group.size:
        out.append("wrapping muscle paths (Scholz2015GeometryPath)")
    if m.muscle_pt_group.size and m.muscle_pts_num.numpy()[m.muscle_pt_group.numpy()].max() > 32:
        out.append("point paths of more than 32 points")
    moving = m.site_moving_qposadr.numpy()[_point_path_sites(m)]
    if ((moving[:, :1] >= 0) & (moving < 0)).any():  # (point_path.apply_moving_site_force needs all three)
        out.append("moving path points without a coordinate for each location function")
    return out


def _point_path_sites(m) -> list[int]:
    """ The point paths' sites """
    adr, num = m.muscle_pts_adr.numpy(), m.muscle_pts_num.numpy()
    return [s for i in m.muscle_pt_group.numpy() for s in range(int(adr[i]), int(adr[i] + num[i]))]


def nterms(dimension: int, order: int) -> int:
    return sum(1 for _ in polynomial_exponents(dimension, order))


def spec_from_model(m, d) -> MuscleSpec:
    nm = m.nmuscle
    dim = m.fn_path_dimension.numpy()
    qadr = m.fn_path_qpos_adr.numpy()
    start = m.fn_path_term_start.numpy()
    coeffs = m.fn_path_term_coeffs.numpy()
    groups = tuple((int(do[0]), int(do[1]), tuple(int(x) for x in g.numpy()))
                   for do, g in zip(m.muscle_fn_group_dim_order, m.muscle_fn_groups))
    qpos_adr = tuple(tuple(int(x) for x in qadr[mid][:dim[mid]]) for mid in range(nm))  # (none for point paths)

    per_q = [[] for _ in range(m.nq)]  # (muscle, dof) per coordinate, in muscle id order
    for mid in range(nm):
        for i, q in enumerate(qpos_adr[mid]):
            per_q[q].append((mid, i))
    entries = [e for x in per_q for e in x]
    pos = {e: k for k, e in enumerate(entries)}
    pt = point_path_spec(m) if m.muscle_pt_group.size else PointPathSpec()
    wpb = WORLDS_PER_BLOCK
    if pt.muscles:
        wpb = max(1, min(wpb, SHARED_BUDGET // _shared_bytes(nm, m.nq, len(entries), pt)))
    # Four warps per world shorten the adaptive tail. When enough worlds are
    # active to saturate the GPU, sharing a block improves throughput instead.
    # Specialize small batches to remove the dense path and its register cost.
    limit = SPLIT_WORLDS_PER_SM * d.qpos.device.sm_count if not pt.muscles and nm > 32 else 0
    return MuscleSpec(
        nmuscle=nm, nq=m.nq,
        activation_dgf=m.opt.activation_type == ActivationType.DGF,
        groups=groups, qpos_adr=qpos_adr,
        coeffs=tuple(tuple(float(coeffs[start[mid] + t]) for t in range(nterms(dim, order)) for mid in ids)
                     for dim, order, ids in groups),
        entry_pos=tuple(tuple(pos[(mid, i)] for i in range(len(qpos_adr[mid]))) for mid in range(nm)),
        qf_adr=tuple(int(x) for x in np.cumsum([0] + [len(x) for x in per_q])),
        qf_muscle=tuple(mid for mid, _ in entries),
        order=tuple(int(x) for x in np.argsort(m.muscle_metadata.numpy()["ignore_tendon_compliance"], kind="stable")),
        pt=pt,
        worlds_per_block=wpb, split_limit=-1 if limit and d.nworld <= limit else limit,
    )


def _shared_bytes(nm: int, nq: int, nfne: int, pt: PointPathSpec) -> int:
    """
    An upper bound of a world's shared memory in the observation variants of bolt::muscles_kernel
    (include/muscle_kernel.cuh): MusShared, PtShared, and the larger of MusInfoShared and PtObsShared, in bytes
    """
    nps, nmov, nchunk = max(len(pt.site_body), 1), max(len(pt.mov_fn) // 3, 1), max(len(pt.chunk_body), 1)
    return (16 + 8 * nq + 12 * nm + 4 * max(nfne, 1)) + (52 * pt.nbody + 12 * nps + 12 * nmov + 24 * nchunk) + \
        max(32 * (52 + 32 + 28), 12 * nps) + 16


def point_path_spec(m) -> PointPathSpec:
    adr, num = m.muscle_pts_adr.numpy(), m.muscle_pts_num.numpy()
    muscles = sorted((int(x) for x in m.muscle_pt_group.numpy()), key=lambda i: -int(num[i]))  # (stable)
    body_all, cond_all = m.site_bodyid.numpy(), m.site_cond_qposadr.numpy()
    mov_fn_all, mov_q_all = m.site_moving_fnadr.numpy(), m.site_moving_qposadr.numpy()
    loc0, sites = [], []
    for i in muscles:
        loc0.append(len(sites))
        sites += range(int(adr[i]), int(adr[i] + num[i]))
    site_mov, mov_fn, mov_q = [], [], []
    for s in sites:
        moving = mov_fn_all[s, 0] >= 0
        site_mov.append(len(mov_fn) // 3 if moving else -1)
        if moving:
            mov_fn += [int(x) for x in mov_fn_all[s]]
            mov_q += [int(x) for x in mov_q_all[s]]
    site_body = [int(body_all[s]) for s in sites]
    body_sites = sorted(range(len(sites)), key=lambda k: (site_body[k], sites[k]))
    per_body = [site_body.count(b) for b in range(m.nbody)]
    chunk_size = _chunk_size(per_body)
    chunks = [(b, min(chunk_size, n - i)) for b, n in enumerate(per_body) for i in range(0, n, chunk_size)]
    qm_entry = sorted(range(len(mov_q)), key=lambda e: (mov_q[e], e))

    parent = m.body_parentid.numpy()
    ancestors = []  # per body: itself and its ancestors
    for b in range(m.nbody):
        chain = [b]
        while chain[-1] != 0 and parent[chain[-1]] != chain[-1]:
            chain.append(int(parent[chain[-1]]))
        ancestors.append(set(chain))
    dadr, ndof = m.mob_dofadr.numpy(), m.mob_dofnum.numpy()
    subtree = [sum(1 << i for i in range(n) if b in ancestors[site_body[k0 + i]])
               for k0, n in zip(loc0, (int(num[i]) for i in muscles)) for b in range(m.nbody)]
    return PointPathSpec(
        muscles=tuple(muscles), site0=tuple(int(adr[i]) for i in muscles), loc0=tuple(loc0),
        num=tuple(int(num[i]) for i in muscles), site_id=tuple(sites), site_body=tuple(site_body),
        site_cond=tuple(int(cond_all[s]) for s in sites), site_mov=tuple(site_mov), mov_fn=tuple(mov_fn),
        mov_q=tuple(mov_q), body_sites=tuple(body_sites), chunk_size=chunk_size,
        chunk_adr=_offsets([n for _, n in chunks]), chunk_body=tuple(b for b, _ in chunks),
        body_chunk_adr=_offsets([sum(1 for c, _ in chunks if c == b) for b in range(m.nbody)]),
        qm_adr=_offsets([mov_q.count(q) for q in range(m.nq)]),
        qm_entry=tuple(qm_entry),
        nbody=m.nbody, nv=m.nv, nfunctions=m.nfunctions,
        mob_type=tuple(int(x) for x in m.mob_type.numpy()), qadr=tuple(int(x) for x in m.mob_qposadr.numpy()),
        dadr=tuple(int(x) for x in dadr), ndof=tuple(int(x) for x in ndof),
        subtree=tuple(subtree),
        coupler_indep_qpos=_ints(m.coupler_indep_qposadr, m.ncoupler),
        coupler_dep_qpos=_ints(m.coupler_dep_qposadr, m.ncoupler),
    )


def _chunk_size(per_body: list[int]) -> int:
    """
    The chunk size of the bodies' sites with the shortest sums: the rounds of 32 chunks times their size, then the most
    chunks of a body
    """
    def cost(c: int) -> int:
        return -(-sum(-(-n // c) for n in per_body) // 32) * c + max(-(-n // c) for n in per_body)
    return min(range(1, max(per_body) + 1), key=cost)


def _offsets(counts: list[int]) -> tuple:
    return tuple(int(x) for x in np.cumsum([0] + counts))


def _ints(a, n: int) -> tuple:
    return tuple(int(x) for x in a.numpy()) if n else ()


def _arr(ctype: str, name: str, values) -> str:
    values = list(values) or [0]
    if ctype == "float":
        body = ", ".join(_f(v) for v in values)
    elif ctype == "unsigned":
        body = ", ".join(f"{int(v)}u" for v in values)
    else:
        body = ", ".join(str(int(v)) for v in values)
    return f"__device__ const {ctype} {name}[{len(values)}] = {{{body}}};"


def _f(x: float) -> str:
    return f"{float(x)!r}f"


def poly_evaluator(dimension: int, order: int) -> str:
    """ CUDA of generate_polynomial_evaluator.generate_poly_evaluator: the length and its gradient, term t's
    coefficient at c[t * n] """
    lines = [f"__device__ __forceinline__ float poly_d{dimension}_o{order}(const float* __restrict__ c, int n, "
             f"const float (&qp)[{dimension}][{order + 1}], float (&df)[{dimension}]) {{",
             "    float length = 0.0f;"]
    lines += [f"    df[{i}] = 0.0f;" for i in range(dimension)]
    for k, powers in enumerate(polynomial_exponents(dimension, order)):
        c = f"c[{k} * n]"
        term = [c] + [f"qp[{dof}][{p}]" for dof, p in enumerate(powers) if p > 0]
        lines.append(f"    length += {' * '.join(term)};")
        for dof, p in enumerate(powers):
            if p > 0:
                factors = [c, _f(p)]
                for i, p_i in enumerate(powers):
                    if i == dof:
                        if p_i - 1 > 0:
                            factors.append(f"qp[{i}][{p_i - 1}]")
                    elif p_i > 0:
                        factors.append(f"qp[{i}][{p_i}]")
                lines.append(f"    df[{dof}] += {' * '.join(factors)};")
    lines += ["    return length;", "}"]
    return "\n".join(lines)


def _tasks(spec: MuscleSpec, worlds: int) -> list[list[tuple[int, int]]]:
    """ Per warp of a block, its share of the function paths: (group, first item) per 32 consecutive items of a group,
    whose item j is muscle j % len(muscles) of the block's world j // len(muscles). The warps get the tasks longest
    first, each to the least loaded one (a task costs its polynomial's terms * (dimension + 1)) """
    tasks = []
    for g, (dim, order, ids) in enumerate(spec.groups):
        cost = nterms(dim, order) * (dim + 1)
        tasks += [(cost, g, i0) for i0 in range(0, len(ids) * worlds, 32)]
    load = [0] * spec.worlds_per_block
    out = [[] for _ in range(spec.worlds_per_block)]
    for cost, g, i0 in sorted(tasks, key=lambda x: -x[0]):
        x = load.index(min(load))
        load[x] += cost
        out[x].append((g, i0))
    return out


def _fn_paths(spec: MuscleSpec, *, split: bool = False) -> str:
    """ The function paths, task by task (_tasks), a lane per path. Group g's table mmodel::FN{g}: per muscle k of the
    group (interleaved, row r at r * len(muscles) + k), its id, then its coordinates, then its force entries'
    positions; its coefficients mmodel::FNC{g} """
    worlds = 1 if split else spec.worlds_per_block
    name = "fn_paths_split" if split else "fn_paths"
    lines = ["template <bool OBS>",
             "__device__ void bolt::" + name + "(const MusArgs& a, int w0, int warp, int lane, MusShared* sh) {"]
    for x, tasks in enumerate(_tasks(spec, worlds)):
        lines.append(f"    if (warp == {x}) {{")
        for g, i0 in tasks:
            dim, order, ids = spec.groups[g]
            n, items = len(ids), len(ids) * worlds
            cond = f"item < {items} && " if i0 + 32 > items else ""
            lines += [
                f"        {{  // dimension {dim}, order {order}: items {i0}.. of {items}",
                f"            const int item = {i0} + lane, wl = item / {n}, k = item % {n};",
                f"            if ({cond}sh[wl].active) {{",
                "                MusShared& s = sh[wl];",
                f"                float qp[{dim}][{order + 1}];",
                "#pragma unroll",
                f"                for (int i = 0; i < {dim}; ++i) {{",
                f"                    const float q = s.qpos[mmodel::FN{g}[(1 + i) * {n} + k]];",
                "                    qp[i][0] = 1.0f;",
                "#pragma unroll",
                f"                    for (int p = 1; p <= {order}; ++p) qp[i][p] = qp[i][p - 1] * q;",
                "                }",
                f"                float df[{dim}];",
                f"                const float length = poly_d{dim}_o{order}(mmodel::FNC{g} + k, {n}, qp, df);",
                f"                store_fn_path<OBS>(a, w0 + wl, s, mmodel::FN{g} + k, {n}, {dim}, length, df);",
                "            }",
                "        }",
            ]
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines)


def _point_path_tables(spec: MuscleSpec) -> list[str]:
    """ The point paths' tables (PointPathSpec): placeholders without point paths (their code is compiled out) """
    p = spec.pt
    return [
        f"constexpr int NPT = {len(p.muscles)}, NPS = {len(p.site_body)}, NMOV = {len(p.mov_fn) // 3}, "
        f"NCOND = {sum(1 for q in p.site_cond if q >= 0)}, NCHUNK = {len(p.chunk_body)};",
        f"constexpr int NB = {p.nbody}, NV = {p.nv}, NFN = {p.nfunctions}, NCPL = {len(p.coupler_dep_qpos)};",
        f"constexpr unsigned MOB_TYPES = {skeleton_spec.mob_types_mask(p.mob_type)}u;",
        _arr("int", "PT_MUSCLE", p.muscles), _arr("int", "PT_SITE0", p.site0), _arr("int", "PT_LOC0", p.loc0),
        _arr("int", "PT_NUM", p.num), _arr("int", "SITE_ID", p.site_id), _arr("int", "SITE_BODY", p.site_body),
        _arr("int", "SITE_COND", p.site_cond), _arr("int", "SITE_MOV", p.site_mov), _arr("int", "MOV_FN", p.mov_fn),
        _arr("int", "MOV_Q", p.mov_q), _arr("int", "BODY_SITES", p.body_sites),
        _arr("int", "CHUNK_ADR", p.chunk_adr), _arr("int", "CHUNK_BODY", p.chunk_body),
        _arr("int", "BODY_CHUNK_ADR", p.body_chunk_adr), _arr("int", "QM_ADR", p.qm_adr),
        _arr("int", "QM_ENTRY", p.qm_entry),
        _arr("int", "TYPE", p.mob_type), _arr("int", "QADR", p.qadr), _arr("int", "DADR", p.dadr),
        _arr("int", "NDOF", p.ndof), _arr("unsigned", "SUBTREE", p.subtree),
        _arr("int", "CPL_INDEP_Q", p.coupler_indep_qpos), _arr("int", "CPL_DEP_Q", p.coupler_dep_qpos),
    ]


def function_tables(s: MuscleSpec) -> list[str]:
    lines = []
    for g, (dim, _, ids) in enumerate(s.groups):
        rows = [list(ids)] + [[s.qpos_adr[mid][i] for mid in ids] for i in range(dim)] + \
               [[s.entry_pos[mid][i] for mid in ids] for i in range(dim)]
        lines.append(_arr("int", f"FN{g}", [x for r in rows for x in r]))
        lines.append(_arr("float", f"FNC{g}", s.coeffs[g]))
    return lines


def generate_source(spec: MuscleSpec) -> str:
    """ The model's muscle tables and device code (the entry points are pipeline.py's) """
    s = spec
    pairs = sorted({(dim, order) for dim, order, _ in s.groups})
    lines = [
        f"// Generated by bolt/_src/cuda/muscle_spec.py for a model with {s.nmuscle} muscles (spec {s.key()}). "
        "Do not edit.",
        "#include \"builtin.h\"",
        "namespace mmodel {",
        f"constexpr int NM = {s.nmuscle}, NQ = {s.nq}, NFNE = {s.qf_adr[-1]}, WPB = {s.worlds_per_block};",
        f"constexpr int SPLIT_LIMIT = {s.split_limit};",
        f"constexpr bool ACTIVATION_DGF = {'true' if s.activation_dgf else 'false'};",
        _arr("int", "QF_ADR", s.qf_adr),
        _arr("int", "QF_MUSCLE", s.qf_muscle),
        _arr("int", "ORDER", s.order),
    ]
    lines += _point_path_tables(s)
    lines += function_tables(s)
    lines += ["}  // namespace mmodel", "#include \"muscle_kernel.cuh\"", "namespace bolt {"]
    lines += [poly_evaluator(dim, order) for dim, order in pairs]
    lines += ["}  // namespace bolt", _fn_paths(s)]
    if s.split_limit:
        lines.append(_fn_paths(s, split=True))
    return "\n".join(lines) + "\n"
