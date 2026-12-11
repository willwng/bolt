""" Locates the OpenSim models used for validation """

from __future__ import annotations

import os
import re

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "data", "models")


def model_path(name: str) -> str:
    return os.path.join(MODELS_DIR, f"{name}.osim")


# Models exercised by the kinematics/dynamics tests
MODEL_NAMES = ["example_model", "example_model2", "hamner_model"]

# Model + fitted function-based paths
FN_PATH_MODEL = "example_model"
FN_PATH_FILE = os.path.join(MODELS_DIR, "example_model_fn.xml")

# Pelvis height at which each model stands with its contacts engaged by ~5 mm
STANDING_PELVIS_HEIGHT = {"example_model": 1.033, "example_model2": 0.915, "hamner_model": 0.973}

# The stateful contacts' stations: SprinterExp's (msk_envs), on the right toes and heel, mirrored on the left foot
_STATEFUL_CONTACT_STATIONS = [("toes", (0.0699, -0.0299, -0.0286)), ("calcn", (0.1499, -0.0282, 0.0)),
                              ("calcn", (0.1499, -0.0282, -0.0227)), ("calcn", (0.0, 0.0, 0.0))]
_STATEFUL_CONTACT = """
                <StatefulHalfspaceContact name="{name}">
                    <radius>0.02</radius>
                    <stiffness>1000000.0</stiffness>
                    <normal_viscosity>0.0725</normal_viscosity>
                    <friction_elasticity>20000</friction_elasticity>
                    <friction_viscosity>282.842712474619</friction_viscosity>
                    <settle_velocity>0.01</settle_velocity>
                    <initial_mu_static>0.95</initial_mu_static>
                    <initial_mu_kinetic>0.5</initial_mu_kinetic>
                    <Station name="station">
                        <socket_parent_frame>/bodyset/{body}</socket_parent_frame>
                        <location>{x} {y} {z}</location>
                    </Station>
                </StatefulHalfspaceContact>"""


def stateful_contact_model(out_dir: str) -> str:
    """
    Writes a copy of FN_PATH_MODEL (so FN_PATH_FILE applies) with Bolt's StatefulHalfspaceContacts (a BoltOnlySet) at
    four of each foot's contact spheres, next to its Hunt-Crossley contacts. Returns the path.
    """
    contacts = "".join(_STATEFUL_CONTACT.format(name=f"{side}_foot_{i}", body=f"{body}_{side[0]}", x=x, y=y,
                                                z=z if side == "right" else -z)
                       for side in ("right", "left") for i, (body, (x, y, z)) in enumerate(_STATEFUL_CONTACT_STATIONS))
    with open(model_path(FN_PATH_MODEL)) as f:
        text = f.read()
    end = "</ForceSet>"
    assert text.count(end) == 1
    text = text.replace(end, f"{end}\n        <BoltOnlySet>\n            <objects>{contacts}\n            </objects>\n"
                             f"        </BoltOnlySet>")
    out_path = os.path.join(out_dir, f"{FN_PATH_MODEL}_stateful_contacts.osim")
    with open(out_path, "w") as f:
        f.write(text)
    return out_path


# Coordinate couplers on FN_PATH_MODEL's feet, the subtalar inversion following the ankle: a scaled linear coupler
# on the right, a spline (curved: the accelerations' bias term) on the left
_COUPLERS = [
    ("ankle_angle_r", "subtalar_angle_r", "<LinearFunction><coefficients> -0.4 0.05</coefficients></LinearFunction>",
     0.5),
    ("ankle_angle_l", "subtalar_angle_l",
     "<SimmSpline><x>-1.2 -0.6 0 0.4 0.9</x><y>0.25 0.08 0 -0.06 0.05</y></SimmSpline>", 1.0),
]
_COUPLER = """
                <CoordinateCouplerConstraint name="{dependent}_coupler">
                    <coupled_coordinates_function>{function}</coupled_coordinates_function>
                    <independent_coordinate_names>{independent}</independent_coordinate_names>
                    <dependent_coordinate_name>{dependent}</dependent_coordinate_name>
                    <scale_factor>{scale}</scale_factor>
                </CoordinateCouplerConstraint>"""


def coupled_model(out_dir: str) -> str:
    """
    Writes a copy of FN_PATH_MODEL (so FN_PATH_FILE applies) with CoordinateCouplerConstraints on the feet (_COUPLERS:
    (independent, dependent, function, scale)). Returns the path
    """
    couplers = "".join(_COUPLER.format(independent=i, dependent=dep, function=f, scale=s) for i, dep, f, s in _COUPLERS)
    with open(model_path(FN_PATH_MODEL)) as f:
        text = f.read()
    empty = "<ConstraintSet name=\"constraintset\">\n            <objects/>"
    assert text.count(empty) == 1
    text = text.replace(empty, f"<ConstraintSet name=\"constraintset\">\n            <objects>{couplers}\n"
                               f"            </objects>")
    out_path = os.path.join(out_dir, f"{FN_PATH_MODEL}_couplers.osim")
    with open(out_path, "w") as f:
        f.write(text)
    return out_path


def _replace_joint(text: str, name: str, new_class: str, extra: str = "") -> str:
    """
    Joint name's block as a new_class joint (its coordinates and frames kept, a custom joint's spatial transform
    dropped), with the elements extra appended
    """
    match = re.search(rf'<(\w+Joint) name="{name}">(.*?)</\1>', text, re.S)
    assert match, name
    inner = re.sub(r"\s*<SpatialTransform>.*?</SpatialTransform>", "", match.group(2), flags=re.S)
    return text[:match.start()] + f'<{new_class} name="{name}">{inner}{extra}\n                </{new_class}>' + \
        text[match.end():]


_COORDINATE = """
                        <Coordinate name="{name}">
                            <default_value>0</default_value>
                            <range>{lo} {hi}</range>
                            <clamped>true</clamped>
                        </Coordinate>"""

# The joints joint_types_model swaps, and to which OpenSim joint
JOINT_SWAPS = {"back": "GimbalJoint", "glenohumeral_r": "GimbalJoint", "glenohumeral_l": "EllipsoidJoint",
               "elbow_r": "UniversalJoint"}
ELLIPSOID_RADII = (0.04, 0.03, 0.05)


def joint_types_model(out_dir: str) -> str:
    """
    Writes a copy of FN_PATH_MODEL (so FN_PATH_FILE applies: the paths name coordinates, which the swapped joints keep)
    with the joints of JOINT_SWAPS swapped, the universal joint given a second coordinate. Returns the path.
    """
    with open(model_path(FN_PATH_MODEL)) as f:
        text = f.read()
    radii = "\n                    <radii_x_y_z>{} {} {}</radii_x_y_z>".format(*ELLIPSOID_RADII)
    for name, cls in JOINT_SWAPS.items():
        text = _replace_joint(text, name, cls, radii if cls == "EllipsoidJoint" else "")
    twist = _COORDINATE.format(name="elbow_twist_r", lo=-0.5, hi=0.5)
    text = re.sub(r'(<UniversalJoint name="elbow_r">.*?)(\s*</coordinates>)', lambda mt: mt.group(1) + twist +
                  mt.group(2), text, count=1, flags=re.S)
    out_path = os.path.join(out_dir, f"{FN_PATH_MODEL}_joint_types.osim")
    with open(out_path, "w") as f:
        f.write(text)
    return out_path

