"""
Loads an OpenSim model, or a scene of several, into Bolt's Model and Data:
    parse (and merge a scene's models) -> model topology -> create Model -> allocate Data
"""
from dataclasses import replace
from typing import Optional

from bolt.loader.allocate_data import allocate_data
from bolt.loader.allocate_data import data_sizes, contact_capacity
from bolt.loader.array_util import allocate_from_annotations
from bolt.types import Contact
from bolt.loader.array_util import allocate_field
from bolt.loader.array_util import assert_all_fields_set
from bolt.loader.converters import geom_helper
from bolt.loader.create_model import create_model
from bolt.loader.create_model import pack_geoms
from bolt.loader.model_load_result import ModelLoadResult
from bolt.loader.model_load_result import make_group_layout
from bolt.loader.model_load_result import make_load_result
from bolt.loader.model_load_result import update_collider_layouts
from bolt.loader.model_merge import merge_parsed_models
from bolt.loader.model_parser import ParsedModel
from bolt.loader.model_parser import parse_osim_model
from bolt.loader.model_topology import build_topology
from bolt.loader.scene import Scene
from bolt.loader.scene import copy_names
from bolt.types import Data
from bolt.types import IntegratorType


def load_model(
        model_path: str,
        n_worlds: int,
        integrator: IntegratorType,
        requires_visuals: bool,
        muscle_fn_path: Optional[str],
        render_kinematic_tree: bool,
) -> ModelLoadResult:
    parsed = parse_osim_model(model_path, requires_visuals, muscle_fn_path)
    return _build(parsed, n_worlds, integrator, requires_visuals, render_kinematic_tree)


def load_scene(
        scene: Scene,
        n_worlds: int,
        integrator: IntegratorType,
        requires_visuals: bool,
        render_kinematic_tree: bool,
) -> ModelLoadResult:
    """ The scene's objects share every world (see scene.py and model_merge.py) """
    objects = []
    for obj in scene.objects:
        parsed = parse_osim_model(obj.model_path, requires_visuals, obj.muscle_fn_path)  # once for all its copies
        objects += [(name, parsed) for name in copy_names(obj)]
    collides = tuple(obj.collide_with_others for obj in scene.objects for _ in range(obj.count))
    load_result = _build(merge_parsed_models(objects, scene.gravity), n_worlds, integrator, requires_visuals,
                         render_kinematic_tree, collides)
    load_result.groups = {obj.name: make_group_layout([load_result.objects[name] for name in copy_names(obj)])
                          for obj in scene.objects}
    return load_result


def update_colliders(load_result: ModelLoadResult):
    """
    Re-packs the colliders in load_result.colliders into the Model (e.g. after adding or editing colliders). In a
    scene, each object's colliders must stay contiguous
    """
    m, d = load_result.model, load_result.data
    # Validate the layouts before changing any live model arrays.
    layout = replace(load_result, objects=load_result.objects.copy(),
                     collider_id_lookup=geom_helper.get_geom_ordering(load_result.colliders))
    if layout.objects:
        update_collider_layouts(layout)
    updated = replace(m)
    pack_geoms(updated, layout.colliders, layout.body_id_lookup, m.body_parentid.list(), m.body_objectid.list())
    assert_all_fields_set(updated)
    capacity = contact_capacity(updated, d.nworld)
    sizes = data_sizes(updated, d.nworld, capacity)
    fields = {name: allocate_field(Data, name, sizes)
              for name in ("geom_X", "geom_cforce", "geom_self_cforce")}
    if capacity != d.naconmax:
        for name in ("collision_pair", "collision_pairid", "collision_worldid"):
            fields[name] = allocate_field(Data, name, sizes)
        fields["contact"] = allocate_from_annotations(Contact, sizes)
    vars(m).update(vars(updated))
    vars(d).update(fields, naconmax=capacity)
    load_result.collider_id_lookup = layout.collider_id_lookup
    load_result.objects, load_result.groups = layout.objects, layout.groups


def _build(
        parsed: ParsedModel,
        n_worlds: int,
        integrator: IntegratorType,
        requires_visuals: bool,
        render_kinematic_tree: bool,
        object_collides: tuple[bool, ...] = (True,),
) -> ModelLoadResult:
    topology = build_topology(parsed, render_kinematic_tree)
    m = create_model(parsed, topology, integrator, requires_visuals, object_collides)
    d = allocate_data(m, n_worlds, integrator)
    return make_load_result(parsed, topology, m, d)
