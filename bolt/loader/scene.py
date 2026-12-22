"""
A scene: several objects (each an OpenSim model, with or without muscles) sharing every world's ground. Load it with
bolt.load_scene
"""
from collections import Counter
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SceneObject:
    """
    name: prefixes every name of the object's components, "<name>/" (e.g. "ball/ball_tx"), or "<name><i>/" for its
      copy i when count > 1 (e.g. "agent1/pelvis_tx")
    model_path: its .osim file
    muscle_fn_path: the function-based paths of its muscles (None: point paths)
    count: number of identical copies, which are consecutive objects (see load_result.groups)
    collide_with_others: whether its colliders touch other objects' colliders (both objects must allow it). Contact
      with the ground and within the object is unaffected
    """
    name: str
    model_path: str
    muscle_fn_path: str | None = None
    count: int = 1
    collide_with_others: bool = True


@dataclass(frozen=True)
class Scene:
    """
    objects: in the order their components are laid out (bodies, coordinates, muscles, colliders, ...)
    gravity: None to take the models' gravity, which must then agree
    """
    objects: tuple[SceneObject, ...]
    gravity: tuple[float, float, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, "objects", tuple(self.objects))
        if self.gravity is not None:
            gravity = tuple(self.gravity)
            if len(gravity) != 3 or not all(isfinite(x) for x in gravity):
                raise ValueError("Scene gravity must have three finite components")
            object.__setattr__(self, "gravity", gravity)
        if not self.objects:
            raise ValueError("A scene needs at least one object")
        groups = set()
        for obj in self.objects:
            if not obj.name or "/" in obj.name:
                raise ValueError(f"Object name '{obj.name}' must be non-empty and not contain '/'")
            if obj.name in groups:
                raise ValueError(f"Duplicate scene group name '{obj.name}'")
            groups.add(obj.name)
            if isinstance(obj.count, bool) or not isinstance(obj.count, int) or obj.count < 1:
                raise ValueError(f"Object '{obj.name}' needs a positive integer count, got {obj.count}")
        counts = Counter(instance_names(self))
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"Duplicate object names in the scene: {duplicates}")


def copy_names(obj: SceneObject) -> list[str]:
    """ The names of obj's copies: its name, or "<name><i>" for count > 1 """
    return [obj.name] if obj.count == 1 else [f"{obj.name}{i}" for i in range(obj.count)]


def instance_names(scene: Scene) -> list[str]:
    """ The names of every object in the scene, copies included, in order (e.g. agent0, agent1, ball) """
    return [name for obj in scene.objects for name in copy_names(obj)]
