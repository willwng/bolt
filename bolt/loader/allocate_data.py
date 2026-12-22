""" Allocates Data using its fields' annotations """
import warp as wp

from bolt.consts import INITIAL_STEP_SIZE
from bolt.loader.array_util import allocate_from_annotations
from bolt.loader.array_util import dataclass_sizes
from bolt.loader.array_util import make_zero
from bolt.loader.converters.geom_helper import _upper_trid_index
from bolt.types import GeomType
from bolt.types import Contact
from bolt.types import Data
from bolt.types import IntegratorDotScratch
from bolt.types import IntegratorStateScratch
from bolt.types import IntegratorType
from bolt.types import Model


def get_num_scratch_states(integrator: IntegratorType) -> tuple[int, int]:
    """ Returns number of additional copies of state and state_dot required for integration """
    if integrator == IntegratorType.EULER_ADAPTIVE:
        return 2, 1
    elif integrator == IntegratorType.RK_MERSON_ADAPTIVE:
        return 2, 5
    elif integrator == IntegratorType.RK4_FIXED:
        return 1, 1  # y_0 and the weighted sum of the stage derivatives
    return 0, 0


def data_sizes(m: Model, n_worlds: int, naconmax: int) -> dict[str, int]:
    """ Names usable as array(...) dims when allocating Data """
    return dataclass_sizes(m.opt, m) | {"nworld": n_worlds, "naconmax": naconmax}


def contact_capacity(m: Model, n_worlds: int) -> int:
    """Upper bound for every filtered candidate and every primitive contact point.

    Keep the multiplicities in sync with the wrappers in collision_primitive.py.
    Each candidate needs one slot even if the narrow phase rejects it.
    """
    g = GeomType
    per_world = int(m.nxn_geom_pair_filtered.shape[0])
    for a, b, points in ((g.PLANE, g.CAPSULE, 2), (g.CAPSULE, g.CAPSULE, 2),
                         (g.CAPSULE, g.BOX, 2), (g.PLANE, g.BOX, 8), (g.BOX, g.BOX, 8)):
        per_world += (points - 1) * int(m.geom_pair_type_count[_upper_trid_index(len(g), a, b)])
    capacity = n_worlds * per_world
    if capacity >= 2**31:
        raise ValueError("The scene exceeds the 32-bit contact index range")
    return capacity


def allocate_data(m: Model, n_worlds: int, integrator: IntegratorType) -> Data:
    naconmax = contact_capacity(m, n_worlds)

    # Arrays are allocated as zeros from their types.array(...) annotations; only non-array fields and arrays whose
    # size isn't a Model/Data field are passed explicitly
    sizes = data_sizes(m, n_worlds, naconmax)
    # Scratch space for adaptive integrators
    n_int_states, n_int_dot_states = get_num_scratch_states(integrator)
    integrator_scratch = [allocate_from_annotations(IntegratorStateScratch, sizes) for _ in range(n_int_states)]
    integrator_dot_scratch = [allocate_from_annotations(IntegratorDotScratch, sizes) for _ in range(n_int_dot_states)]
    # Custom joints may need up to 6 additional vectors: [f(q), f'(q), f''(q)] for each 6 functions
    num_mob_scratch = 3 if m.njnts_cst == 0 else 6
    d = allocate_from_annotations(
        Data, sizes,
        nworld=n_worlds,
        naconmax=naconmax,
        integrator_scratch=integrator_scratch,
        integrator_dot_scratch=integrator_dot_scratch,
        contact=allocate_from_annotations(Contact, sizes),
        mob_scratch=make_zero((n_worlds, m.nbody, num_mob_scratch), dtype=wp.vec3),
    )

    # Non-zero initial values
    d.world_reset.fill_(True)
    d.rng_state.fill_(wp.rand_init(0))
    d.step_size.fill_(INITIAL_STEP_SIZE)
    d.actual_step_size.fill_(INITIAL_STEP_SIZE)
    d.qvel_scales.fill_(1.0)
    d.z_scales.fill_(1.0)
    d.a_act.fill_(0.5)
    d.m_excitations.fill_(0.5)
    d.a_excitations.fill_(0.5)
    return d
