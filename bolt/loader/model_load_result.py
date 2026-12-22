from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace

import numpy as np

from bolt.loader.converters import actuator_helper
from bolt.loader.converters import coordinate_force_helper
from bolt.loader.converters import geom_helper
from bolt.loader.converters import joint_helper
from bolt.loader.converters import muscle_helper
from bolt.loader.converters import visual_helper
from bolt.loader.converters.converted_objects import GROUND
from bolt.loader.converters.converted_objects import GeomData
from bolt.loader.model_merge import object_of
from bolt.loader.model_parser import ParsedModel
from bolt.loader.model_topology import ModelTopology
from bolt.types import Data
from bolt.types import MeshLoadResult
from bolt.types import Model


@dataclass
class ObjectLayout:
    """
    Where one object of a scene is: the contiguous range of ids of each kind of its components, and lookups by its
    components' own names (without the "<object>/" prefix) of ids relative to the range's start. E.g. the object's
    qpos are d.qpos[:, layout.qpos], its coordinate "pelvis_tx" at layout.qpos.start + qpos_id_lookup["pelvis_tx"].
    Sites are numbered among all sites (Model.nsite)
    """
    name: str
    bodies: slice
    qpos: slice
    dofs: slice
    muscles: slice
    actuators: slice
    colliders: slice
    stl_contacts: slice
    sites_muscle: slice
    sites_contact: slice
    sites_marker: slice
    sites_rem: slice
    body_id_lookup: dict[str, int]
    qpos_id_lookup: dict[str, int]
    dof_id_lookup: dict[str, int]
    muscle_id_lookup: dict[str, int]
    actuator_id_lookup: dict[str, int]
    collider_id_lookup: dict[str, int]
    limit_id_lookup: dict[str, tuple[float, float]]


@dataclass
class GroupLayout:
    """
    The copies of one scene object (SceneObject.count): consecutive objects of equal sizes, whose lookups (local ids)
    are the same. Copy c's component with local id i has id span.start + c * n + i, e.g. qpos qpos.start + c * nq + i,
    so the (nworld, count * nq) array d.qpos[:, group.qpos] reshapes to (nworld, count, nq)
    """
    copies: list[ObjectLayout]
    # The size of each copy
    nbody: int
    nq: int
    nv: int
    nmuscle: int
    nactuator: int
    ngeom: int
    # The span of every copy
    bodies: slice
    qpos: slice
    dofs: slice
    muscles: slice
    actuators: slice
    colliders: slice
    # Every copy's lookups
    body_id_lookup: dict[str, int]
    qpos_id_lookup: dict[str, int]
    dof_id_lookup: dict[str, int]
    muscle_id_lookup: dict[str, int]
    actuator_id_lookup: dict[str, int]
    collider_id_lookup: dict[str, int]
    limit_id_lookup: dict[str, tuple[float, float]]


@dataclass
class ModelLoadResult:
    """
    The lookups map names (prefixed "<object>/" in a scene) to ids among all the components.
    objects, groups: a scene's objects by name (copies included, e.g. "agent0"), and scene objects by name (e.g.
      "agent", whose copies are agent0, agent1...). Empty for a single model
    """
    model: Model
    data: Data
    root_free: bool
    body_id_lookup: dict[str, int]
    dof_id_lookup: dict[str, int]
    qpos_id_lookup: dict[str, int]
    limit_id_lookup: dict[str, tuple[float, float]]
    muscle_id_lookup: dict[str, int]
    actuator_id_lookup: dict[str, int]
    collider_id_lookup: dict[str, int]
    mesh_load_results: list[MeshLoadResult]
    colliders: list[GeomData]
    objects: dict[str, ObjectLayout] = field(default_factory=dict)
    groups: dict[str, GroupLayout] = field(default_factory=dict)


def make_load_result(parsed: ParsedModel, topology: ModelTopology, m: Model, d: Data) -> ModelLoadResult:
    load_result = ModelLoadResult(
        model=m,
        data=d,
        root_free=joint_helper.check_root_free(topology.joints),
        body_id_lookup=topology.body_ordering,
        qpos_id_lookup=topology.qpos_ordering,
        dof_id_lookup=topology.dof_ordering,
        limit_id_lookup=coordinate_force_helper.create_limit_id_lookup(parsed.limit_forces, topology.qpos_ordering),
        muscle_id_lookup=muscle_helper.get_muscle_ordering(parsed.muscles),
        actuator_id_lookup=actuator_helper.get_actuator_ordering(parsed.activation_actuators),
        collider_id_lookup=geom_helper.get_geom_ordering(parsed.geoms),
        mesh_load_results=visual_helper.create_mesh_load_results(parsed.visuals),
        colliders=parsed.geoms,
    )
    if parsed.objects:
        load_result.objects = _make_object_layouts(parsed, topology, load_result)
    return load_result


def make_group_layout(copies: list[ObjectLayout]) -> GroupLayout:
    """ The layout of a scene object's copies, checking they are consecutive, of equal sizes, with the same lookups """
    names = [copy.name for copy in copies]
    sizes, spans, lookups = {}, {}, {}
    for kind, size in _GROUP_SIZES.items():
        ranges = [getattr(copy, kind) for copy in copies]
        start, n = ranges[0].start, ranges[0].stop - ranges[0].start
        if any(r != slice(start + c * n, start + (c + 1) * n) for c, r in enumerate(ranges)):
            raise ValueError(f"The {kind} of the copies {names} aren't consecutive and of equal sizes: {ranges}")
        sizes[size], spans[kind] = n, slice(start, start + len(copies) * n)
    for lookup in _LOOKUPS:
        lookups[lookup] = getattr(copies[0], lookup)
        if any(getattr(copy, lookup) != lookups[lookup] for copy in copies[1:]):
            raise ValueError(f"The copies {names} have different {lookup}s")
    return GroupLayout(copies=copies, **sizes, **spans, **lookups)


def update_collider_layouts(load_result: ModelLoadResult):
    """ After the colliders changed (model_loader.update_colliders): every object's and group's colliders """
    names = list(load_result.objects)
    if len(load_result.collider_id_lookup) != len(load_result.colliders):
        raise ValueError("Duplicate collider names in the scene")
    for geom in load_result.colliders:
        if geom.body_name not in load_result.body_id_lookup:
            raise ValueError(f"Unknown body '{geom.body_name}' for collider '{geom.name}'")
        # Ground-mounted geometry can be shared or supplied by a particular model.
        if geom.body_name != GROUND and object_of(geom.name, names) != object_of(geom.body_name, names):
            raise ValueError(f"Collider '{geom.name}' and body '{geom.body_name}' belong to different objects")
    ranges = _object_ranges(_owners(load_result.colliders, names), names)
    for name, r in zip(names, ranges):
        load_result.objects[name] = replace(load_result.objects[name], colliders=r,
                                            collider_id_lookup=_local_ids(load_result.collider_id_lookup, name, r))
    load_result.groups = {name: make_group_layout([load_result.objects[copy.name] for copy in group.copies])
                          for name, group in load_result.groups.items()}


# A group's component kinds, with the name of their size per copy
_GROUP_SIZES = {"bodies": "nbody", "qpos": "nq", "dofs": "nv", "muscles": "nmuscle", "actuators": "nactuator",
                "colliders": "ngeom"}
_LOOKUPS = ["body_id_lookup", "qpos_id_lookup", "dof_id_lookup", "muscle_id_lookup", "actuator_id_lookup",
            "collider_id_lookup", "limit_id_lookup"]


def _make_object_layouts(parsed: ParsedModel, topology: ModelTopology,
                         load_result: ModelLoadResult) -> dict[str, ObjectLayout]:
    names = parsed.objects
    body_object = np.array(topology.body_object_id)  # also the object of each body's joint
    owners = {
        "bodies": body_object,
        "qpos": np.repeat(body_object, [joint.num_coordinates for joint in topology.joints]),
        "dofs": np.repeat(body_object, [joint.num_speeds for joint in topology.joints]),
        "muscles": _owners(parsed.muscles, names),
        "actuators": _owners(parsed.activation_actuators, names),
        "colliders": _owners(load_result.colliders, names),
        "stl_contacts": _owners(parsed.stl_contacts, names),
    }
    ranges = {kind: _object_ranges(owner, names) for kind, owner in owners.items()}
    site_groups = {
        "sites_muscle": (parsed.sites_muscle, parsed.site_adr_muscle),
        "sites_contact": (parsed.sites_contact, parsed.site_adr_contact),
        "sites_marker": (parsed.sites_marker, parsed.site_adr_marker),
        "sites_rem": (parsed.sites_rem, parsed.site_adr_rem),
    }
    for kind, (sites, adr) in site_groups.items():
        ranges[kind] = [slice(adr + r.start, adr + r.stop) for r in _object_ranges(_owners(sites, names), names)]

    layouts = {}
    for i, name in enumerate(names):
        r = {kind: object_ranges[i] for kind, object_ranges in ranges.items()}
        layouts[name] = ObjectLayout(
            name=name,
            **r,
            body_id_lookup=_local_ids(load_result.body_id_lookup, name, r["bodies"]),
            qpos_id_lookup=_local_ids(load_result.qpos_id_lookup, name, r["qpos"]),
            dof_id_lookup=_local_ids(load_result.dof_id_lookup, name, r["dofs"]),
            muscle_id_lookup=_local_ids(load_result.muscle_id_lookup, name, r["muscles"]),
            actuator_id_lookup=_local_ids(load_result.actuator_id_lookup, name, r["actuators"]),
            collider_id_lookup=_local_ids(load_result.collider_id_lookup, name, r["colliders"]),
            limit_id_lookup=_unprefixed(load_result.limit_id_lookup, name),
        )
    return layouts


def _owners(components: list, names: list[str]) -> list[int]:
    """ The object of each component, by its name """
    return [object_of(component.name, names) for component in components]


def _object_ranges(owner, names: list[str]) -> list[slice]:
    """
    The range of ids of each object, from the object of each id (-1: none, e.g. the ground, first). Each object's ids
    must be contiguous, in the objects' order. An object without any has an empty range where it would start
    """
    owner = np.asarray(owner, dtype=int)
    owned = np.flatnonzero(owner >= 0)
    ranges, end = [], int(owned[0]) if len(owned) else len(owner)
    for i, name in enumerate(names):
        ids = np.flatnonzero(owner == i)
        if len(ids) == 0:
            ranges.append(slice(end, end))
            continue
        if ids[0] < end or ids[-1] - ids[0] + 1 != len(ids):
            raise ValueError(f"The components of object '{name}' aren't contiguous, after the previous objects': {ids}")
        ranges.append(slice(int(ids[0]), int(ids[-1]) + 1))
        end = ranges[-1].stop
    return ranges


def _unprefixed(lookup: dict, name: str) -> dict:
    """ The entries of the object's components, without the "<name>/" prefix """
    prefix = f"{name}/"
    return {key[len(prefix):]: value for key, value in lookup.items() if key.startswith(prefix)}


def _local_ids(lookup: dict[str, int], name: str, ids: slice) -> dict[str, int]:
    """ The object's ids (in the range ids), relative to the range's start and without the "<name>/" prefix """
    return {key: i - ids.start for key, i in _unprefixed(lookup, name).items()}
