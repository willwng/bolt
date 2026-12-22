"""
The static description of a model's skeleton that the fused kernels are generated from: the tree's topology (levels,
parents, children), each mobilizer's type and addresses, the function counts and the coordinate couplers' coordinates.
Numerical parameters (transforms, masses, function coefficients, coupler scales, ...) are not baked in: the kernels
read them from the Model's arrays, so editing them after loading still takes effect, and the options are kernel
arguments, except implicit damping (m.opt.implicit_damping, implicit_friction_damping), which selects the dynamics'
code.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from bolt.types import MobilizerType

SUPPORTED_DOFNUM = (0, 1, 2, 3, 4, 6)
WORLDS_PER_BLOCK = 4  # at most: fewer when a world's shared memory (_kin_shared_bytes) would exceed SHARED_BUDGET
SHARED_BUDGET = 40 * 1024  # bytes of shared memory per block (the kernels static_assert the 48 KiB limit)
# The dynamics' worlds per warp, at most: fewer when the widest level has more bodies than a world's lanes. Their level
# sweeps keep a few lanes per world busy, so several worlds share a warp's instructions
DYN_WORLDS_PER_WARP = 4


@dataclasses.dataclass(frozen=True)
class SkeletonSpec:
    nbody: int
    nq: int
    nv: int
    nfunctions: int
    ncst: int
    nlinearfn: int
    nconstfn: int
    npolyfn: int
    nsplinefn: int
    nscratch: int  # mob_scratch's vec3 slots per body
    lev_off: tuple
    parent: tuple
    mob_type: tuple
    qadr: tuple
    dadr: tuple
    ndof: tuple
    nqpos: tuple
    cst: tuple
    free_on_ground: tuple
    aba_adr: tuple  # the Model's body_children, as CSR with nbody + 1 offsets
    aba_children: tuple
    sub_adr: tuple  # the children by parent id (the roots are ground's), ascending, as CSR
    sub_children: tuple
    ground_self_parent: bool
    implicit_damping: bool  # h dof_damping on D's diagonal
    implicit_friction_damping: bool  # h body_C_contact in the articulated inertias
    # The coordinate couplers' functions (the last ones, create_model.pack_couplers) and coordinates
    ncoupler: int
    coupler_indep_qpos: tuple
    coupler_indep_dof: tuple
    coupler_dep_qpos: tuple
    coupler_dep_dof: tuple
    # The moving path points' location functions (before the couplers'), which the point paths read in the substeps
    # too: 0 without moving points on point paths
    nmovingfn: int
    worlds_per_block: int
    # The dynamics' launch: worlds per warp (a power of two) and warps per block
    dyn_worlds_per_warp: int
    dyn_warps: int

    def key(self) -> str:
        return hashlib.sha256(repr(self).encode()).hexdigest()[:16]


def _nqpos(t: MobilizerType, ndof: int) -> int:
    return {MobilizerType.FREE: 7, MobilizerType.BALL: 4}.get(t, ndof)


def check_supported(m, d) -> list[str]:
    """ The features of the model the fused skeleton kernels don't support (empty: supported) """
    out = []
    if not d.qpos.device.is_cuda:
        out.append("CPU device")
    bad = sorted(set(m.mob_dofnum.numpy().tolist()) - set(SUPPORTED_DOFNUM))
    if bad:
        out.append(f"mobilizers with {bad} dofs")
    # The level sweeps need the bodies numbered level by level
    ids = np.concatenate([lvl.numpy() for lvl in m.body_tree])
    if not np.array_equal(ids, np.arange(m.nbody)):
        out.append("bodies not numbered level by level")
    return out


def _kin_shared_bytes(nb: int, nv: int, ncst: int) -> int:
    """ A world's bolt::KinShared (include/skeleton.cuh), in bytes """
    return 52 * nb + 48 * max(nv, 1) + max(72 * ncst, 64 * nb)


def _dyn_shared_bytes(nb: int, nv: int, ncpl: int, widest: int, ndi: int) -> int:
    """ A world's bolt::DynShared, in bytes (widest: the widest level's bodies, ndi: the sum of ndof^2) """
    return 56 * nv + 4 * max(ndi, 1) + 96 * widest + max(216 * widest, max(ncpl, 1) * (24 * nb + 4 * nv + 8))


def _dyn_packing(lev_off, nb: int, nv: int, ncpl: int, ndi: int) -> tuple[int, int]:
    """
    The dynamics' worlds per warp and warps per block: up to WORLDS_PER_BLOCK worlds per block, in single-warp blocks
    when the warp has several (the worlds a multiprocessor runs at once are bounded by their shared memory: small
    blocks waste less of it)
    """
    widest = max(b - a for a, b in zip(lev_off, lev_off[1:]))
    dyn_bytes = _dyn_shared_bytes(nb, nv, ncpl, widest, ndi)
    wpw = DYN_WORLDS_PER_WARP
    while wpw > 1 and (32 // wpw < widest or wpw * dyn_bytes > SHARED_BUDGET):
        wpw //= 2
    return wpw, max(1, min(WORLDS_PER_BLOCK // wpw, SHARED_BUDGET // (wpw * dyn_bytes)))


def spec_from_model(m, d) -> SkeletonSpec:
    nb = m.nbody
    levels = [lvl.numpy() for lvl in m.body_tree]
    lev_off = np.cumsum([0] + [len(lvl) for lvl in levels])
    parent = m.body_parentid.numpy()
    mob_type = m.mob_type.numpy()
    ndof = m.mob_dofnum.numpy()

    ch, ch_adr, ch_num = m.body_children.numpy(), m.body_children_adr.numpy(), m.body_children_num.numpy()
    aba_children, aba_adr = [], [0]
    for b in range(nb):
        aba_children += ch[ch_adr[b]:ch_adr[b] + ch_num[b]].tolist()
        aba_adr.append(len(aba_children))

    sub_children, sub_adr = [], [0]
    for b in range(nb):
        sub_children += [c for c in range(1, nb) if parent[c] == b]
        sub_adr.append(len(sub_children))

    coupler_fn = m.coupler_fnadr.numpy().tolist() if m.ncoupler else []
    assert coupler_fn == list(range(m.nfunctions - m.ncoupler, m.nfunctions)), "the couplers' functions come last"

    dyn_wpw, dyn_warps = _dyn_packing(lev_off, nb, m.nv, m.ncoupler, sum(int(n) ** 2 for n in ndof))
    free_on_ground = [bool(parent[b] == 0 and mob_type[b] == MobilizerType.FREE and b > 0) for b in range(nb)]

    moving = m.site_moving_fnadr.numpy()[:, 0] >= 0
    adr, num = m.muscle_pts_adr.numpy(), m.muscle_pts_num.numpy()
    pt_moving = any(moving[adr[i]:adr[i] + num[i]].any() for i in m.muscle_pt_group.numpy())

    return SkeletonSpec(
        nbody=nb, nq=m.nq, nv=m.nv, nfunctions=m.nfunctions, ncst=m.njnts_cst,
        nlinearfn=m.nlinearfn, nconstfn=m.nconstfn, npolyfn=m.npolyfn, nsplinefn=m.nsplinefn,
        nscratch=d.mob_scratch.shape[2],
        lev_off=tuple(int(x) for x in lev_off),
        parent=tuple(int(x) for x in parent),
        mob_type=tuple(int(x) for x in mob_type),
        qadr=tuple(int(x) for x in m.mob_qposadr.numpy()),
        dadr=tuple(int(x) for x in m.mob_dofadr.numpy()),
        ndof=tuple(int(x) for x in ndof),
        nqpos=tuple(_nqpos(MobilizerType(int(t)), int(n)) for t, n in zip(mob_type, ndof)),
        cst=tuple(int(x) for x in m.mob_to_cst_id.numpy()),
        free_on_ground=tuple(free_on_ground),
        aba_adr=tuple(aba_adr), aba_children=tuple(aba_children),
        sub_adr=tuple(sub_adr), sub_children=tuple(sub_children),
        ground_self_parent=bool(parent[0] == 0),
        implicit_damping=bool(m.opt.implicit_damping),
        implicit_friction_damping=bool(m.opt.implicit_friction_damping),
        ncoupler=m.ncoupler,
        coupler_indep_qpos=_ints(m.coupler_indep_qposadr, m.ncoupler),
        coupler_indep_dof=_ints(m.coupler_indep_dofadr, m.ncoupler),
        coupler_dep_qpos=_ints(m.coupler_dep_qposadr, m.ncoupler),
        coupler_dep_dof=_ints(m.coupler_dep_dofadr, m.ncoupler),
        nmovingfn=3 * int(moving.sum()) if pt_moving else 0,
        worlds_per_block=max(1, min(WORLDS_PER_BLOCK, SHARED_BUDGET // _kin_shared_bytes(nb, m.nv, m.njnts_cst))),
        dyn_worlds_per_warp=dyn_wpw, dyn_warps=dyn_warps,
    )


def _ints(a, n: int) -> tuple:
    return tuple(int(x) for x in a.numpy()) if n else ()


def nslots(nbody: int) -> int:
    """ The bodies per lane of the warp-per-world kernels (the generated NSLOT) """
    return (nbody + 31) // 32


def mob_types_mask(mob_type) -> int:
    """ The set of mobilizer types, a bit per MobilizerType (the generated MOB_TYPES) """
    return sum(1 << t for t in set(int(t) for t in mob_type))


def _bool(v: bool) -> str:
    return "true" if v else "false"


def _arr(ctype: str, name: str, values, space: str = "__device__ const") -> str:
    values = list(values) or [0]
    if ctype == "bool":
        body = ", ".join(_bool(v) for v in values)
    else:
        body = ", ".join(str(int(v)) for v in values)
    return f"{space} {ctype} {name}[{len(values)}] = {{{body}}};"


def _level(s: SkeletonSpec, b: int) -> int:
    return next(l for l in range(len(s.lev_off) - 1) if s.lev_off[l] <= b < s.lev_off[l + 1])


def _dyn_body(s: SkeletonSpec) -> str:
    """ bolt::DynBody's packed table: dofs' address; dof count | DI's address << 8; children's range (ABA_ADR, 16 bits
    each); the parent's index in its level """
    diadr = np.cumsum([0] + [n * n for n in s.ndof])
    assert len(s.aba_children) < 1 << 15 and diadr[-1] < 1 << 23, "DYN_BODY's packing"
    rows = [f"{{{s.dadr[b]}, {s.ndof[b] | int(diadr[b]) << 8}, {s.aba_adr[b] | s.aba_adr[b + 1] << 16}, "
            f"{s.parent[b] - s.lev_off[_level(s, s.parent[b])]}}}" for b in range(s.nbody)]
    return f"__device__ const int4 DYN_BODY[{s.nbody}] = {{{', '.join(rows)}}};"


def generate_source(spec: SkeletonSpec) -> str:
    """ The model's skeleton tables and device code (the entry points are pipeline.py's) """
    s = spec
    # A joint width used only on ground children needs no inward transfer to its parent.
    child_dofs = {n for n, parent in zip(s.ndof, s.parent) if parent > 0}
    lines = [
        f"// Generated by bolt/_src/cuda/skeleton_spec.py for a model with {s.nbody} bodies (spec {s.key()}). "
        "Do not edit.",
        "#include \"builtin.h\"",
        "namespace model {",
        f"constexpr int NB = {s.nbody}, NQ = {s.nq}, NV = {s.nv}, NLEV = {len(s.lev_off) - 1};",
        f"constexpr int NSLOT = {nslots(s.nbody)};  // the bodies per lane: lane l's are l + 32 k, k < NSLOT",
        f"constexpr int NFN = {s.nfunctions}, NCST = {s.ncst}, NSCR = {s.nscratch}, WPB = {s.worlds_per_block};",
        f"constexpr unsigned MOB_TYPES = {mob_types_mask(s.mob_type)}u;  // a bit per mobilizer type (bolt::has_mob)",
        f"constexpr int NLINFN = {s.nlinearfn}, NCONSTFN = {s.nconstfn}, NPOLYFN = {s.npolyfn}, "
        f"NSPLINEFN = {s.nsplinefn};",
        f"constexpr bool GROUND_SELF_PARENT = {_bool(s.ground_self_parent)};",
        f"constexpr bool IMPLICIT_DAMPING = {_bool(s.implicit_damping)}, "
        f"IMPLICIT_FRICTION_DAMPING = {_bool(s.implicit_friction_damping)};",
        f"constexpr int NCPL = {s.ncoupler}, NMOVFN = {s.nmovingfn};",
        f"constexpr unsigned DOF_MASK = {sum(1 << n for n in set(s.ndof))}u;",
        f"constexpr unsigned CHILD_DOF_MASK = {sum(1 << n for n in child_dofs)}u;",
        f"constexpr int DYN_WPW = {s.dyn_worlds_per_warp}, DYN_WARPS = {s.dyn_warps};",
        f"constexpr int LEV_OFF[{len(s.lev_off)}] = {{{', '.join(map(str, s.lev_off))}}};",
        _arr("int", "LEV_BEGIN", s.lev_off, "__constant__"),  # (read by all lanes at once)
        f"constexpr int LEV_MAXW = {max(b - a for a, b in zip(s.lev_off, s.lev_off[1:]))};",
        f"constexpr int NDI = {sum(n * n for n in s.ndof)};",
        _dyn_body(s),
        _arr("int", "CHILD_I", [c - s.lev_off[_level(s, c)] for c in s.aba_children]),
        _arr("int", "LEVEL", [_level(s, b) for b in range(s.nbody)]),
        _arr("int", "PARENT", s.parent),
        _arr("int", "TYPE", s.mob_type),
        _arr("int", "QADR", s.qadr),
        _arr("int", "DADR", s.dadr),
        _arr("int", "NDOF", s.ndof),
        _arr("int", "NQPOS", s.nqpos),
        _arr("int", "CST", s.cst),
        _arr("bool", "FREE_ON_GROUND", s.free_on_ground),
        _arr("int", "ABA_ADR", s.aba_adr),
        _arr("int", "ABA_CHILDREN", s.aba_children),
        _arr("int", "SUB_ADR", s.sub_adr),
        _arr("int", "SUB_CHILDREN", s.sub_children),
        _arr("int", "CPL_INDEP_Q", s.coupler_indep_qpos),
        _arr("int", "CPL_INDEP_D", s.coupler_indep_dof),
        _arr("int", "CPL_DEP_Q", s.coupler_dep_qpos),
        _arr("int", "CPL_DEP_D", s.coupler_dep_dof),
        "}  // namespace model",
        "#include \"skeleton.cuh\"",
    ]
    return "\n".join(lines) + "\n"
