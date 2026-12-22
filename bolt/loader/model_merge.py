"""
Merges the parsed models of a scene's objects into one, so that they share every world's ground. Every name of an
object's components is prefixed with "<object>/" (e.g. "agent1/pelvis_tx"), since the loader uses names as ids
"""
import copy
import dataclasses
import types
import typing
from collections import Counter
from functools import cache

import numpy as np
import warp as wp

from bolt.loader.converters.converted_objects import GROUND
from bolt.loader.converters.converted_objects import GROUND_BODY
from bolt.loader.converters.converted_objects import GROUND_COLLIDER
from bolt.loader.converters.converted_objects import GROUND_JOINT
from bolt.loader.converters.converted_objects import GROUND_PARENT
from bolt.loader.converters.converted_objects import NO_DOF
from bolt.loader.converters.converted_objects import NameMarker
from bolt.loader.converters.converted_objects import PADDED_DOF
from bolt.loader.converters.converted_objects import USE_POINT_PATH
from bolt.loader.model_parser import ParsedModel

# Names shared by every object, which are never prefixed
_SHARED_NAMES = {GROUND, GROUND_PARENT, NO_DOF, PADDED_DOF}
# Components of the shared ground, which belong to no object
_GROUND_NAMES = {GROUND, GROUND_JOINT.name, GROUND_COLLIDER.name}
# The fields of ParsedModel that list components
_COMPONENT_LISTS = [f.name for f in dataclasses.fields(ParsedModel) if f.name not in ("gravity", "objects")]


def merge_parsed_models(objects: list[tuple[str, ParsedModel]], gravity: wp.vec3 | None) -> ParsedModel:
    """
    The objects (name, parsed model) one after another in every component list, after a single ground body, joint and
    collider. Several objects may share a parsed model (copies): each gets its own prefixed copy.
    gravity: None to take the models' gravity, which must then agree
    """
    for name, parsed in objects:
        if parsed.objects:
            raise ValueError(f"Object '{name}': expected the parsed model of a single object")
    merged = ParsedModel(
        gravity=_common_gravity(objects) if gravity is None else wp.vec3(gravity),
        **{name: [] for name in _COMPONENT_LISTS},
        objects=[name for name, _ in objects],
    )
    merged.bodies.append(GROUND_BODY)
    merged.joints.append(GROUND_JOINT)
    merged.geoms.append(GROUND_COLLIDER)
    for name, parsed in objects:
        prefixed = _prefixed(_without_ground(parsed), f"{name}/")
        for field in _COMPONENT_LISTS:
            getattr(merged, field).extend(getattr(prefixed, field))
    _check_unique_names(merged)
    return merged


def object_of(name: str, objects: list[str]) -> int:
    """
    The index in objects of the object that a component's name belongs to (by its "<object>/" prefix), -1 for the
    shared ground and placeholders. A single model (no objects) is one object
    """
    if name in _GROUND_NAMES or name in _SHARED_NAMES:
        return -1
    if not objects:
        return 0
    head, sep, _ = name.partition("/")
    if not sep or head not in objects:
        raise ValueError(f"'{name}' belongs to none of the objects {objects}")
    return objects.index(head)


def _common_gravity(objects: list[tuple[str, ParsedModel]]) -> wp.vec3:
    first, first_parsed = objects[0]
    for name, parsed in objects[1:]:
        if not np.allclose(np.array(parsed.gravity), np.array(first_parsed.gravity)):
            raise ValueError(f"Object '{name}' has gravity {parsed.gravity}, but '{first}' has {first_parsed.gravity}. "
                             f"Set the scene's gravity to override them")
    return first_parsed.gravity


def _without_ground(parsed: ParsedModel) -> ParsedModel:
    """ Shallow copy of parsed without its ground body, joint and collider (the merged model has its own) """
    if parsed.bodies[0] is not GROUND_BODY or parsed.joints[0] is not GROUND_JOINT or parsed.geoms[0] is not GROUND_COLLIDER:
        raise ValueError("Expected the parsed model to start with the ground body, joint and collider")
    return dataclasses.replace(parsed, bodies=parsed.bodies[1:], joints=parsed.joints[1:], geoms=parsed.geoms[1:])


def _prefixed(parsed: ParsedModel, prefix: str) -> ParsedModel:
    """ Deep copy of parsed with every Name field prefixed. The copy keeps the sharing of sites between lists """
    # Point-path muscles share the USE_POINT_PATH placeholder, which is compared by value so must keep its name
    parsed = copy.deepcopy(parsed, memo={id(USE_POINT_PATH): USE_POINT_PATH})
    _prefix_names(parsed, prefix, seen={id(USE_POINT_PATH)})
    return parsed


@cache
def _field_hints(cls):
    return typing.get_type_hints(cls, include_extras=True)


def _prefix_names(obj, prefix: str, seen: set[int]):
    """ Prefixes, in place, every Name field of the dataclass obj and of the dataclasses it contains """
    if id(obj) in seen:  # e.g. a muscle path point, which is also in sites_muscle
        return
    seen.add(id(obj))
    hints = _field_hints(type(obj))
    for f in dataclasses.fields(obj):
        setattr(obj, f.name, _prefix_value(getattr(obj, f.name), hints[f.name], prefix, seen))


def _prefix_value(value, hint, prefix: str, seen: set[int]):
    if value is None:
        return None
    hint = _strip_optional(hint)
    if _is_name(hint):
        return value if value in _SHARED_NAMES else f"{prefix}{value}"
    if dataclasses.is_dataclass(value):
        _prefix_names(value, prefix, seen)
        return value
    if isinstance(value, (list, tuple)):
        args = typing.get_args(hint)
        if isinstance(value, tuple) and args and args[-1] is not Ellipsis:
            elem_hints = args  # fixed-length tuple, e.g. tuple[Name, Name, Name]
        else:
            elem_hints = [args[0] if args else None] * len(value)  # list[X], tuple[X, ...], or bare list
        return type(value)(_prefix_value(v, h, prefix, seen) for v, h in zip(value, elem_hints))
    return value


def _is_name(hint) -> bool:
    """ Whether the type hint is Name (Annotated with NameMarker) """
    return typing.get_origin(hint) is typing.Annotated and any(isinstance(a, NameMarker) for a in hint.__metadata__)


def _strip_optional(hint):
    """ X | None -> X """
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return hint


def _check_unique_names(merged: ParsedModel):
    """ Names are used as ids by the loader, ensure no duplicates """
    groups = {
        "body": [body.name for body in merged.bodies],
        "joint": [joint.name for joint in merged.joints],
        "coordinate": [c for joint in merged.joints for c in joint.coordinates],
        "collider": [geom.name for geom in merged.geoms],
        "muscle": [muscle.name for muscle in merged.muscles],
        "actuator": [actuator.name for actuator in merged.activation_actuators],
    }
    for kind, names in groups.items():
        duplicates = [name for name, count in Counter(names).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate {kind} names after merging: {duplicates}")
