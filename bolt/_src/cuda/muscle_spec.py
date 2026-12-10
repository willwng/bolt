"""
The static description of a model's muscles that the fused muscle kernel is generated from: the function-based paths,
grouped by the (dimension, order) of their polynomial, with their coordinates and coefficients, the force entries (a
function path's coordinates) sorted by coordinate, and the order the contraction runs over the muscles in. The
polynomials are emitted as CUDA with the terms and operations of bolt/tools/generate_polynomial_evaluator.py's Warp
functions. Muscle parameters are read from the Model's arrays; the polynomial coefficients are baked into the kernel
(the Model's when the pipeline is built).
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from bolt.tools.generate_polynomial_evaluator import polynomial_exponents
from bolt.types import ActivationType
from bolt.types import ContractionType

WORLDS_PER_BLOCK = 4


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
    worlds_per_block: int = WORLDS_PER_BLOCK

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
    if m.muscle_pt_group.size or m.muscle_wrap_group.size:
        out.append("point or wrapping muscle paths (only function-based ones)")
    return out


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
    qpos_adr = tuple(tuple(int(x) for x in qadr[mid][:dim[mid]]) for mid in range(nm))

    per_q = [[] for _ in range(m.nq)]  # (muscle, dof) per coordinate, in muscle id order
    for mid in range(nm):
        for i, q in enumerate(qpos_adr[mid]):
            per_q[q].append((mid, i))
    entries = [e for x in per_q for e in x]
    pos = {e: k for k, e in enumerate(entries)}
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
    )


def _arr(ctype: str, name: str, values) -> str:
    values = list(values) or [0]
    if ctype == "float":
        body = ", ".join(_f(v) for v in values)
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


def _tasks(spec: MuscleSpec) -> list[list[tuple[int, int]]]:
    """ Per warp of a block, its share of the function paths: (group, first item) per 32 consecutive items of a group,
    whose item j is muscle j % len(muscles) of the block's world j // len(muscles). The warps get the tasks longest
    first, each to the least loaded one (a task costs its polynomial's terms * (dimension + 1)) """
    tasks = []
    for g, (dim, order, ids) in enumerate(spec.groups):
        cost = nterms(dim, order) * (dim + 1)
        tasks += [(cost, g, i0) for i0 in range(0, len(ids) * spec.worlds_per_block, 32)]
    load = [0] * spec.worlds_per_block
    out = [[] for _ in range(spec.worlds_per_block)]
    for cost, g, i0 in sorted(tasks, key=lambda x: -x[0]):
        x = load.index(min(load))
        load[x] += cost
        out[x].append((g, i0))
    return out


def _fn_paths(spec: MuscleSpec) -> str:
    """ The function paths, task by task (_tasks), a lane per path. Group g's table mmodel::FN{g}: per muscle k of the
    group (interleaved, row r at r * len(muscles) + k), its id, then its coordinates, then its force entries'
    positions; its coefficients mmodel::FNC{g} """
    lines = ["template <bool OBS>",
             "__device__ void bolt::fn_paths(const MusArgs& a, int w0, int warp, int lane, MusShared* sh) {"]
    for x, tasks in enumerate(_tasks(spec)):
        lines.append(f"    if (warp == {x}) {{")
        for g, i0 in tasks:
            dim, order, ids = spec.groups[g]
            n, items = len(ids), len(ids) * spec.worlds_per_block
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
        f"constexpr bool ACTIVATION_DGF = {'true' if s.activation_dgf else 'false'};",
        _arr("int", "QF_ADR", s.qf_adr),
        _arr("int", "QF_MUSCLE", s.qf_muscle),
        _arr("int", "ORDER", s.order),
    ]
    for g, (dim, _, ids) in enumerate(s.groups):
        rows = [list(ids)] + [[s.qpos_adr[mid][i] for mid in ids] for i in range(dim)] + \
               [[s.entry_pos[mid][i] for mid in ids] for i in range(dim)]
        lines.append(_arr("int", f"FN{g}", [x for r in rows for x in r]))
        lines.append(_arr("float", f"FNC{g}", s.coeffs[g]))
    lines += ["}  // namespace mmodel", "#include \"muscle_kernel.cuh\"", "namespace bolt {"]
    lines += [poly_evaluator(dim, order) for dim, order in pairs]
    lines += ["}  // namespace bolt", _fn_paths(s)]
    return "\n".join(lines) + "\n"
