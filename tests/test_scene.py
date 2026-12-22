"""
Scenes (bolt.load_scene): several objects sharing a world. Every object's components are contiguous and its local
lookups are its model's, objects apart from each other move as their models do alone, objects collide unless one of
them doesn't collide with others, and a single model (bolt.load_model) is unchanged
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest
import warp as wp

import bolt
from bolt._src.pipeline import forward
from bolt.loader.model_merge import merge_parsed_models
from bolt.loader.model_parser import parse_osim_model
from models import STANDING_PELVIS_HEIGHT, model_path

N_WORLDS = 4
N_COPIES = 2
# hamner_model has Hunt-Crossley foot contacts, example_model2 stateful contacts
NAMES = ["hamner_model", "example_model2"]
BALL = "ball"
# Each model's root coordinates (<root>_tx, ...), and the height at which it touches the ground by ~5 mm
ROOTS = {**{name: ("pelvis", height) for name, height in STANDING_PELVIS_HEIGHT.items()}, BALL: ("ball", 0.105)}
SEPARATION = 5.0  # lateral distance (m) between objects in the replication test, so they don't touch
RTOL = 1e-4  # relative to the largest magnitude of each field


def _components(lookup: dict) -> dict:
    """ lookup without placeholders (e.g. "__NO_DOF") """
    return {name: i for name, i in lookup.items() if not name.startswith("__")}


@functools.cache
def _single(name: str) -> bolt.ModelLoadResult:
    return bolt.load_model(model_path=model_path(name), n_worlds=N_WORLDS, integrator=bolt.IntegratorType.EULER_FIXED,
                           requires_visuals=False)


def _scene(name: str, collide: bool = True, ball_collides: bool = True) -> bolt.ModelLoadResult:
    """ N_COPIES of the model (scene object "agent", collide: with others) and a ball """
    scene = bolt.Scene((bolt.SceneObject("agent", model_path(name), count=N_COPIES, collide_with_others=collide),
                        bolt.SceneObject("ball", model_path(BALL), collide_with_others=ball_collides)))
    return bolt.load_scene(scene, n_worlds=N_WORLDS, integrator=bolt.IntegratorType.EULER_FIXED, requires_visuals=False)


@pytest.fixture(scope="module", params=NAMES)
def name(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def scene(name):
    return _scene(name)


def _object_models(name: str) -> dict[str, str]:
    """ The model of each object of _scene(name) """
    return {**{f"agent{c}": name for c in range(N_COPIES)}, "ball": BALL}


def test_single_model_unchanged(name):
    lr = _single(name)
    m, d = lr.model, lr.data
    assert m.nobject == 1 and m.object_collides == (True,)
    assert lr.objects == {} and lr.groups == {}
    np.testing.assert_array_equal(m.body_objectid.numpy(), [-1] + [0] * (m.nbody - 1))
    # Bodies numbered level by level
    np.testing.assert_array_equal(np.concatenate([level.numpy() for level in m.body_tree]), np.arange(m.nbody))
    assert d.grf.shape == (N_WORLDS,)
    assert d.grf.ptr == d.object_grf.ptr
    assert bolt.grf(d).shape == (N_WORLDS, 3) and bolt.object_grf(d).shape == (N_WORLDS, 1, 3)


def test_layout(name, scene):
    m = scene.model
    models = _object_models(name)
    assert list(scene.objects) == list(models) and m.nobject == len(models)
    assert m.object_collides == (True,) * len(models)
    with pytest.raises(ValueError, match="object_grf"):
        bolt.grf(scene.data)

    # The objects' ranges cover every id, after the ground's body and collider
    objects = list(scene.objects.values())
    for kind, total, first in [("bodies", m.nbody, 1), ("qpos", m.nq, 0), ("dofs", m.nv, 0), ("muscles", m.nmuscle, 0),
                               ("actuators", m.nactuator, 0), ("colliders", m.ngeom, 1),
                               ("stl_contacts", m.nstlcontact, 0)]:
        ranges = [getattr(obj, kind) for obj in objects]
        assert [r.start for r in ranges] == [first] + [r.stop for r in ranges[:-1]], kind
        assert ranges[-1].stop == total, kind
    for group in ("muscle", "contact", "marker", "rem"):
        ranges = [getattr(obj, f"sites_{group}") for obj in objects]
        adr = getattr(m, f"site_adr_{group}")
        assert ranges[0].start == adr and ranges[-1].stop == adr + getattr(m, f"nsite_{group}")
        assert [r.start for r in ranges[1:]] == [r.stop for r in ranges[:-1]]

    body_object = m.body_objectid.numpy()
    assert body_object[0] == -1
    for i, obj in enumerate(objects):
        single = _single(models[obj.name])
        m1 = single.model

        # Local lookups are the model's, and every prefixed name follows the layout
        assert obj.qpos_id_lookup == _components(single.qpos_id_lookup)
        assert obj.dof_id_lookup == _components(single.dof_id_lookup)
        assert obj.body_id_lookup == {n: b - 1 for n, b in single.body_id_lookup.items() if n != bolt.GROUND}
        assert obj.collider_id_lookup == {n: g - 1 for n, g in single.collider_id_lookup.items() if g > 0}
        assert obj.muscle_id_lookup == single.muscle_id_lookup
        assert obj.actuator_id_lookup == single.actuator_id_lookup
        assert obj.limit_id_lookup == _components(single.limit_id_lookup)
        for n, q in obj.qpos_id_lookup.items():
            assert scene.qpos_id_lookup[f"{obj.name}/{n}"] == obj.qpos.start + q

        # The object's slice of the per-body, per-geom and per-site parameters is its model's
        b, offset = obj.bodies, obj.bodies.start - 1
        assert (body_object[b] == i).all()
        np.testing.assert_array_equal(m.body_mass.numpy()[b], m1.body_mass.numpy()[1:])
        parents1 = m1.body_parentid.numpy()[1:]
        np.testing.assert_array_equal(m.body_parentid.numpy()[b], np.where(parents1 == 0, 0, parents1 + offset))
        np.testing.assert_array_equal(m.mob_qposadr.numpy()[b], m1.mob_qposadr.numpy()[1:] + obj.qpos.start)
        np.testing.assert_array_equal(m.mob_dofadr.numpy()[b], m1.mob_dofadr.numpy()[1:] + obj.dofs.start)
        geoms1 = m1.geom_bodyid.numpy()[1:]
        np.testing.assert_array_equal(m.geom_bodyid.numpy()[obj.colliders], np.where(geoms1 == 0, 0, geoms1 + offset))
        for group in ("muscle", "contact", "marker", "rem"):
            adr1 = getattr(m1, f"site_adr_{group}")
            sites1 = m1.site_bodyid.numpy()[adr1:adr1 + getattr(m1, f"nsite_{group}")]
            np.testing.assert_array_equal(m.site_bodyid.numpy()[getattr(obj, f"sites_{group}")],
                                          np.where(sites1 == 0, 0, sites1 + offset))
        np.testing.assert_array_equal(m.muscle_pts_adr.numpy()[obj.muscles],
                                      m1.muscle_pts_adr.numpy() + obj.sites_muscle.start - m1.site_adr_muscle)


def test_groups(name, scene):
    m1 = _single(name).model
    agents, ball = scene.groups["agent"], scene.groups["ball"]
    assert [copy.name for copy in agents.copies] == [f"agent{c}" for c in range(N_COPIES)]
    assert [copy.name for copy in ball.copies] == ["ball"]
    assert (agents.nbody, agents.nq, agents.nv) == (m1.nbody - 1, m1.nq, m1.nv)
    assert (agents.nmuscle, agents.nactuator, agents.ngeom) == (m1.nmuscle, m1.nactuator, m1.ngeom - 1)
    assert agents.qpos == slice(0, N_COPIES * m1.nq) and ball.qpos == scene.objects["ball"].qpos
    assert agents.qpos_id_lookup == agents.copies[1].qpos_id_lookup == _components(_single(name).qpos_id_lookup)

    # The group's span reshapes to (world, copy, local id)
    q = np.random.default_rng(0).standard_normal((N_WORLDS, scene.model.nq))
    per_copy = q[:, agents.qpos].reshape(N_WORLDS, N_COPIES, agents.nq)
    for c, copy in enumerate(agents.copies):
        np.testing.assert_array_equal(per_copy[:, c], q[:, copy.qpos])


def _random_state(name: str, lr: bolt.ModelLoadResult, rng: np.random.Generator) -> dict[str, np.ndarray]:
    m = lr.model
    root, height = ROOTS[name]
    qpos = np.zeros((N_WORLDS, m.nq), dtype=np.float32)
    qpos[:, lr.qpos_id_lookup[f"{root}_ty"]] = height
    qpos[:, lr.qpos_id_lookup[f"{root}_quat_w"]] = 1.0
    return {
        "qpos": qpos,
        "qvel": rng.uniform(-0.3, 0.3, size=(N_WORLDS, m.nv)).astype(np.float32),
        "m_act": rng.uniform(0.05, 0.9, size=(N_WORLDS, m.nmuscle)).astype(np.float32),
        "m_excitations": rng.uniform(0.0, 1.0, size=(N_WORLDS, m.nmuscle)).astype(np.float32),
        "a_act": rng.uniform(0.2, 0.8, size=(N_WORLDS, m.nactuator)).astype(np.float32),
        "a_excitations": rng.uniform(0.0, 1.0, size=(N_WORLDS, m.nactuator)).astype(np.float32),
    }


def _set_state(lr: bolt.ModelLoadResult, state: dict[str, np.ndarray]):
    m, d = lr.model, lr.data
    for key, value in state.items():
        if value.size:
            getattr(d, key).assign(value)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    forward.fwd(m, d)


@pytest.mark.parametrize("collide", [True, False])
def test_objects_apart_match_their_models(name, collide):
    """
    Objects far apart, each in a state of its model, have its model's derivatives and ground reaction force. Each
    object is compared with its model moved as far: in float32, moving a model 5 m already changes stiff derivatives
    such as fiber velocities by ~1e-4
    """
    lr = _scene(name, collide, ball_collides=collide)
    models = _object_models(name)
    rng = np.random.default_rng(0)
    states = {}
    for i, (obj, model) in enumerate(models.items()):
        states[obj] = _random_state(model, _single(model), rng)
        root = ROOTS[model][0]
        states[obj]["qpos"][:, _single(model).qpos_id_lookup[f"{root}_tz"]] += i * SEPARATION
    # The objects' ranges are in order and cover every coordinate, muscle and actuator
    _set_state(lr, {key: np.concatenate([state[key] for state in states.values()], axis=1) for key in states[BALL]})
    d = lr.data
    got = {key: getattr(d, key).numpy() for key in ("qacc", "m_state_dot", "m_act_dot", "a_act_dot", "object_grf")}

    for i, (obj, model) in enumerate(models.items()):
        layout, single = lr.objects[obj], _single(model)
        _set_state(single, states[obj])
        d1 = single.data
        assert np.abs(d1.grf.numpy()).max() > 0.0, f"{obj} doesn't touch the ground"
        fields = [("qacc", layout.dofs), ("m_state_dot", layout.muscles), ("m_act_dot", layout.muscles),
                  ("a_act_dot", layout.actuators), ("object_grf", slice(i, i + 1))]
        for key, ids in fields:
            ref = getattr(d1, key).numpy()
            if ref.size:
                atol = RTOL * max(np.abs(ref).max(), 1.0)
                np.testing.assert_allclose(got[key][:, ids], ref, rtol=0.0, atol=atol, err_msg=f"{key} of {obj}")
    np.testing.assert_allclose(bolt.object_grf(d).cpu().numpy(), d.grf.numpy())


def _pair_objects(m) -> np.ndarray:
    """ The objects (-1: ground) of the two colliders of each candidate collider pair """
    geom_object = m.body_objectid.numpy()[m.geom_bodyid.numpy()]
    return geom_object[m.nxn_geom_pair_filtered.numpy()]


def _cross_object_contacts(lr: bolt.ModelLoadResult) -> int:
    """ Number of penetrating contacts between colliders of different objects, over all worlds """
    m, d = lr.model, lr.data
    n = min(int(d.nacon.numpy()[0]), d.naconmax)
    dist = d.contact.dist.numpy()[:n]
    geom_object = m.body_objectid.numpy()[m.geom_bodyid.numpy()]
    o1, o2 = geom_object[d.contact.geom.numpy()[:n]].T
    return int(((o1 >= 0) & (o2 >= 0) & (o1 != o2) & (dist < 0.0)).sum())


@pytest.mark.parametrize("collide", [True, False])
def test_collide_with_others(name, collide):
    """
    Overlapping copies touch each other only if they collide with others. The ball doesn't collide with others: it
    keeps its ground contact only
    """
    single = _single(name)
    if single.model.ngeom < 2:
        pytest.skip("no colliders besides the ground")
    lr = _scene(name, collide, ball_collides=False)
    m1, m = single.model, lr.model
    ball = list(lr.objects).index("ball")

    # Candidate pairs: each copy's own and with the ground, every pair across copies if they collide, the ball's with
    # the ground
    ngeom = lr.groups["agent"].ngeom
    cross = N_COPIES * (N_COPIES - 1) // 2 * ngeom * ngeom if collide else 0
    assert m.nxn_geom_pair_filtered.shape[0] == N_COPIES * m1.nxn_geom_pair_filtered.shape[0] + cross + 1
    ball_pairs = _pair_objects(m)[(_pair_objects(m) == ball).any(axis=1)]
    np.testing.assert_array_equal(np.sort(ball_pairs, axis=1), [[-1, ball]])

    # The copies in the same pose at the same place
    states = [_random_state(name, single, np.random.default_rng(1))] * N_COPIES
    states.append(_random_state(BALL, _single(BALL), np.random.default_rng(2)))
    _set_state(lr, {key: np.concatenate([state[key] for state in states], axis=1) for key in states[0]})
    if collide:
        assert _cross_object_contacts(lr) > 0
        assert np.abs(lr.data.body_self_cforce.numpy()).max() > 0.0
    else:
        assert _cross_object_contacts(lr) == 0


def test_update_colliders():
    """ Re-packing a scene's colliders updates the layouts, which must stay contiguous """
    lr = bolt.load_scene(bolt.Scene((bolt.SceneObject("ball", model_path(BALL), count=2),)), n_worlds=N_WORLDS,
                         integrator=bolt.IntegratorType.EULER_FIXED, requires_visuals=False)
    ball0, ball1 = lr.colliders[1:]
    assert (lr.objects["ball0"].colliders, lr.objects["ball1"].colliders) == (slice(1, 2), slice(2, 3))

    # A second collider on each ball, next to its first
    lr.colliders[2:2] = [dataclasses.replace(ball0, name="ball0/extra")]
    lr.colliders.append(dataclasses.replace(ball1, name="ball1/extra"))
    bolt.update_colliders(lr)
    assert (lr.objects["ball0"].colliders, lr.objects["ball1"].colliders) == (slice(1, 3), slice(3, 5))
    assert lr.objects["ball1"].collider_id_lookup == {"ball_contact": 0, "extra": 1}
    assert lr.groups["ball"].ngeom == 2 and lr.groups["ball"].colliders == slice(1, 5)

    # Not next to the other colliders of its ball
    lr.colliders.append(dataclasses.replace(ball0, name="ball0/stray"))
    with pytest.raises(ValueError, match="contiguous"):
        bolt.update_colliders(lr)


def test_scene_errors():
    path = model_path(BALL)
    with pytest.raises(ValueError, match="at least one object"):
        bolt.Scene(())
    with pytest.raises(ValueError, match="'/'"):
        bolt.Scene((bolt.SceneObject("a/b", path),))
    with pytest.raises(ValueError, match="count"):
        bolt.Scene((bolt.SceneObject("ball", path, count=0),))
    with pytest.raises(ValueError, match="Duplicate"):
        bolt.Scene((bolt.SceneObject("ball", path), bolt.SceneObject("ball", path)))
    with pytest.raises(ValueError, match="Duplicate"):  # the copies ball0, ball1 and another ball1
        bolt.Scene((bolt.SceneObject("ball", path, count=2), bolt.SceneObject("ball1", path)))


def test_gravity():
    """ The objects' gravity must agree, unless the scene sets it """
    ball = parse_osim_model(model_path(BALL), requires_visuals=False, muscle_fn_path=None)
    moon = dataclasses.replace(ball, gravity=wp.vec3(0.0, -1.62, 0.0))
    assert np.allclose(merge_parsed_models([("a", ball), ("b", ball)], None).gravity, ball.gravity)
    with pytest.raises(ValueError, match="gravity"):
        merge_parsed_models([("a", ball), ("b", moon)], None)
    merged = merge_parsed_models([("a", ball), ("b", moon)], wp.vec3(0.0, -3.0, 0.0))
    assert np.allclose(merged.gravity, [0.0, -3.0, 0.0])


def test_group_name_cannot_shadow_single_instance():
    path = model_path(BALL)
    with pytest.raises(ValueError, match="Duplicate"):
        bolt.Scene((bolt.SceneObject("ball", path), bolt.SceneObject("ball", path, count=2)))


@pytest.mark.parametrize("count", [True, 1.5])
def test_invalid_copy_count(count):
    with pytest.raises(ValueError, match="count"):
        bolt.Scene((bolt.SceneObject("ball", model_path(BALL), count=count),))


@pytest.mark.parametrize("gravity", [(0, -9.8), (0, np.nan, 0), (0, -np.inf, 0)])
def test_invalid_scene_gravity(gravity):
    with pytest.raises(ValueError, match="gravity"):
        bolt.Scene((bolt.SceneObject("ball", model_path(BALL)),), gravity=gravity)


def test_reject_inconsistent_collider_update():
    scene = bolt.Scene((bolt.SceneObject("a", model_path(BALL)), bolt.SceneObject("b", model_path(BALL))))
    lr = bolt.load_scene(scene, n_worlds=1, integrator=bolt.IntegratorType.EULER_FIXED, requires_visuals=False)
    a, b = lr.colliders[1:]
    original = lr.model.geom_bodyid
    layouts = lr.objects
    lr.colliders[1] = dataclasses.replace(a, body_name=b.body_name)
    with pytest.raises(ValueError, match="different objects"):
        bolt.update_colliders(lr)
    lr.colliders[1] = a
    lr.colliders.insert(1, a)
    with pytest.raises(ValueError, match="Duplicate collider"):
        bolt.update_colliders(lr)
    assert lr.model.geom_bodyid is original
    assert lr.objects is layouts


def test_inter_object_force_balance():
    """Two overlapping spheres in the air exchange momentum without a ground reaction."""
    scene = bolt.Scene((bolt.SceneObject("ball", model_path(BALL), count=2),))
    lr = bolt.load_scene(scene, n_worlds=2, integrator=bolt.IntegratorType.EULER_FIXED, requires_visuals=False)
    m, d = lr.model, lr.data
    q = d.qpos.numpy().copy()
    for obj in lr.groups["ball"].copies:
        q[:, obj.qpos.start + obj.qpos_id_lookup["ball_ty"]] = 1.0
    q[:, lr.qpos_id_lookup["ball1/ball_tx"]] = [0.21, 0.25]
    d.qpos.assign(q)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    forces = d.body_F_contact.numpy()[:, 1:, 3:]
    assert forces[0, 0, 0] < 0
    np.testing.assert_allclose(forces[0, 0], -forces[0, 1])
    np.testing.assert_array_equal(forces[1], 0)
    np.testing.assert_array_equal(d.object_grf.numpy(), 0)


def test_scene_cuda_level_indices(scene):
    """Validate the generated ABA tables even on a CPU-only installation."""
    from bolt._src.cuda import skeleton_spec

    spec = skeleton_spec.spec_from_model(scene.model, scene.data)
    levels, indices = skeleton_spec._levels(spec)
    assert spec.lev_body != tuple(range(spec.nbody))
    assert sorted(spec.lev_body) == list(range(spec.nbody))
    for b in range(1, spec.nbody):
        assert levels[spec.parent[b]] == levels[b] - 1
        assert spec.lev_body[spec.lev_off[levels[b]] + indices[b]] == b
    assert "LEV_IDENTITY = false" in skeleton_spec.generate_source(spec)
