"""
The static description of a model's forces that the fused force kernel is generated from: the geoms and the
candidate pairs of the collision broadphase (the Model's filtered nxn pairs, their geoms ordered by type as the
broadphase orders them, and the pairs sorted by type pair, so the kernel's rounds of 32 pairs hardly diverge), the
stateful contacts' bodies and sites, each dof's limit forces and actuators, and whether the dynamics need the contacts'
friction damping (implicit friction damping). Parameters (geom sizes and contact properties, stiffnesses, limit
ranges, the stateful contacts' planes and parameters, ...) are read from the Model's arrays.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from bolt.types import GeomType

from . import skeleton_spec

SUPPORTED_PAIRS = {(GeomType.PLANE, GeomType.SPHERE), (GeomType.PLANE, GeomType.CAPSULE),
                   (GeomType.SPHERE, GeomType.SPHERE), (GeomType.SPHERE, GeomType.CAPSULE),
                   (GeomType.CAPSULE, GeomType.CAPSULE)}
SHARED_BUDGET = 40 * 1024  # bytes of shared memory per block


@dataclasses.dataclass(frozen=True)
class ForceSpec:
    nbody: int
    nq: int
    nv: int
    nlimit: int
    nact: int
    mob_type: tuple
    qadr: tuple
    dadr: tuple
    ndof: tuple
    geom_body: tuple
    geom_type: tuple
    pair_g1: tuple
    pair_g2: tuple
    stl_body: tuple
    stl_site: tuple
    lim_adr: tuple  # nv + 1 offsets into lim_id
    lim_id: tuple
    act_adr: tuple  # nv + 1 offsets into act_id
    act_id: tuple
    implicit_friction_damping: bool  # the ground contacts' friction damping matrices (body_C_contact)
    worlds_per_block: int

    def key(self) -> str:
        return hashlib.sha256(repr(self).encode()).hexdigest()[:16]


def check_supported(m, d) -> list[str]:
    """ The features of the model the fused force kernel doesn't support (empty: supported) """
    out = []
    if not d.qpos.device.is_cuda:
        out.append("CPU device")
    if m.nstlcontact and (m.site_moving_fnadr.numpy()[m.stl_contact.numpy()["siteid"], 0] >= 0).any():
        out.append("stateful contacts on moving sites")
    if m.nswingtwist:
        out.append("swing-twist limits")
    gt = m.geom_type.numpy()
    pairs = {tuple(sorted((GeomType(int(gt[a])), GeomType(int(gt[b]))))) for a, b in m.nxn_geom_pair_filtered.numpy()}
    if pairs - SUPPORTED_PAIRS:
        out.append(f"geom pairs {sorted((a.name, b.name) for a, b in pairs - SUPPORTED_PAIRS)}")
    if (m.nxn_pairid_filtered.numpy()[:, 1] >= 0).any() if m.nxn_pairid_filtered.shape[0] else False:
        out.append("collision sensors")
    return out


def _csr(n: int, items: list[tuple[int, int]]):
    """ items (row, value), in order: offsets and values grouped by row, the order kept within a row """
    rows = [[] for _ in range(n)]
    for r, v in items:
        rows[r].append(v)
    adr = np.concatenate([[0], np.cumsum([len(x) for x in rows])]).astype(int)
    return tuple(int(x) for x in adr), tuple(v for x in rows for v in x)


def spec_from_model(m, d) -> ForceSpec:
    gt = m.geom_type.numpy()
    gb = m.geom_bodyid.numpy()
    pairs = []
    for a, b in m.nxn_geom_pair_filtered.numpy():  # collision_driver._add_geom_pair's order
        a, b = int(a), int(b)
        pairs.append((b, a) if gt[a] > gt[b] else (a, b))
    pairs.sort(key=lambda p: (gt[p[0]], gt[p[1]]))  # stable: in the broadphase's order within a type pair
    lims = m.coordinate_limit_force.numpy() if m.nlimitforce else []
    lim_adr, lim_id = _csr(m.nv, [(int(lf["dof_adr"]), i) for i, lf in enumerate(lims)])
    acts = m.actuator_metadata.numpy() if m.nactuator else []
    act_adr, act_id = _csr(m.nv, [(int(am["coordinate"]), i) for i, am in enumerate(acts)])
    stl = m.stl_contact.numpy() if m.nstlcontact else []

    per_world = 32 * m.ngeom + 8 * m.nv + 4 * (m.nlimitforce + m.nactuator) + 2 * len(pairs) + 64
    return ForceSpec(
        nbody=m.nbody, nq=m.nq, nv=m.nv, nlimit=m.nlimitforce, nact=m.nactuator,
        mob_type=tuple(int(x) for x in m.mob_type.numpy()),
        qadr=tuple(int(x) for x in m.mob_qposadr.numpy()),
        dadr=tuple(int(x) for x in m.mob_dofadr.numpy()),
        ndof=tuple(int(x) for x in m.mob_dofnum.numpy()),
        geom_body=tuple(int(x) for x in gb), geom_type=tuple(int(x) for x in gt),
        pair_g1=tuple(a for a, _ in pairs), pair_g2=tuple(b for _, b in pairs),
        stl_body=tuple(int(c["bodyid"]) for c in stl), stl_site=tuple(int(c["siteid"]) for c in stl),
        lim_adr=lim_adr, lim_id=lim_id, act_adr=act_adr, act_id=act_id,
        implicit_friction_damping=bool(m.opt.implicit_friction_damping),
        worlds_per_block=max(1, min(8, SHARED_BUDGET // per_world)),
    )


def _arr(name: str, values) -> str:
    values = list(values) or [0]
    return f"__device__ const int {name}[{len(values)}] = {{{', '.join(str(int(v)) for v in values)}}};"


def generate_source(spec: ForceSpec) -> str:
    """ The model's force tables and device code (the entry points are pipeline.py's) """
    s = spec
    lines = [
        f"// Generated by bolt/_src/cuda/force_spec.py for a model with {s.nbody} bodies and {len(s.pair_g1)} "
        f"candidate pairs (spec {s.key()}). Do not edit.",
        "#include \"builtin.h\"",
        "namespace fmodel {",
        f"constexpr int NB = {s.nbody}, NQ = {s.nq}, NV = {s.nv}, NGEOM = {len(s.geom_body)}, "
        f"NPAIR = {len(s.pair_g1)}, NSTL = {len(s.stl_body)}, NLIMIT = {s.nlimit}, NACT = {s.nact}, "
        f"WPB = {s.worlds_per_block};",
        f"constexpr bool IMPLICIT_FRICTION_DAMPING = {'true' if s.implicit_friction_damping else 'false'};",
        f"constexpr unsigned MOB_TYPES = {skeleton_spec.mob_types_mask(s.mob_type)}u;",
        f"constexpr int NSLOT = {skeleton_spec.nslots(s.nbody)};",
        _arr("TYPE", s.mob_type), _arr("QADR", s.qadr), _arr("DADR", s.dadr), _arr("NDOF", s.ndof),
        _arr("GEOM_BODY", s.geom_body), _arr("GEOM_TYPE", s.geom_type),
        _arr("PAIR_G1", s.pair_g1), _arr("PAIR_G2", s.pair_g2), _arr("STL_BODY", s.stl_body),
        _arr("STL_SITE", s.stl_site),
        _arr("LIM_ADR", s.lim_adr), _arr("LIM_ID", s.lim_id), _arr("ACT_ADR", s.act_adr), _arr("ACT_ID", s.act_id),
        "}  // namespace fmodel",
        "#include \"force_kernel.cuh\"",
    ]
    return "\n".join(lines) + "\n"
