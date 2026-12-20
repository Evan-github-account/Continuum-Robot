"""Forward kinematics for the three-segment, disk-spacer continum robot.

Tendon routing: every tendon runs from its base motor through the disks of all
proximal segments and terminates at the end of its own segment. With N tendons
per segment (3 or 4, set in robot_config.json), segment 1 (base) disks have 3N
holes, segment 2 disks 2N, and segment 3 (tip) disks N. Each segment's tendons
are 360/N degrees apart, and the segments are offset (by default 360/(3N)
degrees: 40 for N = 3, 30 for N = 4) so no two tendons share a hole.

The tendon layout is module state: call ``set_tendon_layout`` once at startup
(before any solve) to change it; the default is three tendons per segment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SEGMENTS = 3
MIN_TENDONS_PER_SEGMENT = 3
MAX_TENDONS_PER_SEGMENT = 6

TENDONS_PER_SEGMENT = 3
SEGMENT_ANGLE_OFFSETS_DEG: tuple[float, ...] = ()
TENDON_ANGLES_DEG: tuple[tuple[float, ...], ...] = ()
_ANGLES = np.zeros(0)
_DIRECTIONS = np.zeros((0, 2))  # (3N, 2)
_OWNER = np.zeros(0, dtype=int)  # segment where each tendon terminates
_ROUTING = np.zeros((0, 2 * SEGMENTS))


def default_segment_offsets_deg(tendons_per_segment: int) -> tuple[float, ...]:
    """Offsets that spread all 3N tendons evenly around the base disk."""
    step = 360.0 / (SEGMENTS * tendons_per_segment)
    return tuple(step * section for section in range(SEGMENTS))


def set_tendon_layout(tendons_per_segment: int = 3,
                      segment_offsets_deg=None) -> None:
    """Set the number of tendons per segment and the segment angle offsets.

    Tendon t of segment s sits at offset_s + t * 360 / N degrees. Raises
    ValueError when two tendons would share a hole on the base disk.
    """
    global TENDONS_PER_SEGMENT, SEGMENT_ANGLE_OFFSETS_DEG, TENDON_ANGLES_DEG
    global _ANGLES, _DIRECTIONS, _OWNER, _ROUTING
    if (isinstance(tendons_per_segment, bool)
            or not isinstance(tendons_per_segment, (int, np.integer))
            or not MIN_TENDONS_PER_SEGMENT <= tendons_per_segment
            <= MAX_TENDONS_PER_SEGMENT):
        raise ValueError(
            f"Tendons per segment must be an integer from {MIN_TENDONS_PER_SEGMENT} "
            f"to {MAX_TENDONS_PER_SEGMENT}.")
    count = int(tendons_per_segment)
    if segment_offsets_deg is None:
        offsets = default_segment_offsets_deg(count)
    else:
        offsets = tuple(float(value) for value in segment_offsets_deg)
        if len(offsets) != SEGMENTS or not all(np.isfinite(offsets)):
            raise ValueError(f"Give {SEGMENTS} finite segment angle offsets (deg).")
    angles_deg = tuple(
        tuple((offset + 360.0 / count * tendon) % 360.0 for tendon in range(count))
        for offset in offsets
    )
    flat = np.mod(np.array(angles_deg).ravel(), 360.0)
    gaps = np.abs((flat[:, None] - flat[None, :] + 180.0) % 360.0 - 180.0)
    np.fill_diagonal(gaps, np.inf)
    if np.min(gaps) < 1e-6:
        raise ValueError("Two tendons share a hole: change the segment angle offsets.")
    angles = np.radians(flat)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    owner = np.repeat(np.arange(SEGMENTS), count)
    # Routing matrix: tendon j passes through segment i when i <= owner(j).
    routing = np.zeros((SEGMENTS * count, 2 * SEGMENTS))
    for j in range(SEGMENTS * count):
        for i in range(owner[j] + 1):
            routing[j, 2 * i:2 * i + 2] = directions[j]
    TENDONS_PER_SEGMENT = count
    SEGMENT_ANGLE_OFFSETS_DEG = offsets
    TENDON_ANGLES_DEG = angles_deg
    _ANGLES, _DIRECTIONS, _OWNER, _ROUTING = angles, directions, owner, routing


def tendons_per_segment() -> int:
    return TENDONS_PER_SEGMENT


def tendon_angles_deg() -> tuple[tuple[float, ...], ...]:
    return TENDON_ANGLES_DEG


set_tendon_layout(3)


STANDARD_GRAVITY = 9.81  # m/s^2


@dataclass(frozen=True)
class GravityLoad:
    """Gravity on the disks (backbone mass lumped in) and an optional tip payload.

    ``vector_mps2`` is gravity in the robot base frame (z = robot axis at the base),
    so the mounting direction is chosen by rotating this vector.
    """
    vector_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    disk_mass_g: float = 0.0
    tip_mass_g: float = 0.0
    disks_per_segment: int = 6

    def __post_init__(self):
        vector = np.asarray(self.vector_mps2, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError("Gravity vector must contain three finite values.")
        for name, value in (("Disk mass", self.disk_mass_g),
                            ("Tip payload", self.tip_mass_g)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative finite number.")
        if (not isinstance(self.disks_per_segment, (int, np.integer))
                or not 2 <= self.disks_per_segment <= 30):
            raise ValueError("Disks per segment must be an integer from 2 to 30.")

    @property
    def active(self) -> bool:
        return bool(np.any(np.asarray(self.vector_mps2) != 0)
                    and (self.disk_mass_g > 0 or self.tip_mass_g > 0))


@dataclass(frozen=True)
class TendonState:
    backbone_points: np.ndarray
    segment_points: tuple[np.ndarray, ...]
    disk_rings: tuple[np.ndarray, ...]
    hole_centers: tuple[np.ndarray, ...]
    tendon_paths: tuple[np.ndarray, ...]
    tip_position: np.ndarray
    tip_direction: np.ndarray
    bend_angles: np.ndarray
    bend_directions: np.ndarray
    tendon_tensions_N: np.ndarray
    tip_rotation: np.ndarray


def _rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def _rotation_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


def _section_rotation(bend_direction: float, angle_along: float) -> np.ndarray:
    return (_rotation_z(bend_direction) @ _rotation_y(angle_along)
            @ _rotation_z(-bend_direction))


def _arc_points(length: float, bend_angle: float, bend_direction: float,
                samples: int) -> np.ndarray:
    arc = np.linspace(0.0, length, samples)
    if bend_angle < 1e-10:
        return np.column_stack((np.zeros_like(arc), np.zeros_like(arc), arc))
    angle_along = bend_angle * (arc / length)
    radius_factor = length / bend_angle
    return np.column_stack((
        radius_factor * (1.0 - np.cos(angle_along)) * np.cos(bend_direction),
        radius_factor * (1.0 - np.cos(angle_along)) * np.sin(bend_direction),
        radius_factor * np.sin(angle_along),
    ))


def _stiffness_diagonal(lengths: np.ndarray, bending_stiffness: float) -> np.ndarray:
    return np.repeat(bending_stiffness / np.asarray(lengths, dtype=float), 2)


def _arc_terms(angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(1 - cos a) / a^2 and sin(a) / a, smooth through a = 0."""
    small = np.abs(angle) < 1e-4
    safe = np.where(small, 1.0, angle)
    squared = angle * angle
    f1 = np.where(small, 0.5 - squared / 24.0, (1.0 - np.cos(safe)) / safe ** 2)
    f2 = np.where(small, 1.0 - squared / 6.0, np.sin(safe) / safe)
    return f1, f2


def _bend_rotation(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Batched end rotation of a constant-curvature arc with bend vector (bx, by).

    Rodrigues form I + f2 K + f1 K^2 with K = [[0, 0, bx], [0, 0, by],
    [-bx, -by, 0]] (rotation vector (-by, bx, 0)), written out entry by entry.
    """
    bx = np.asarray(bx, dtype=float)
    by = np.asarray(by, dtype=float)
    f1, f2 = _arc_terms(np.hypot(bx, by))
    xy = -f1 * bx * by
    rotation = np.empty(bx.shape + (3, 3))
    rotation[..., 0, 0] = 1.0 - f1 * bx * bx
    rotation[..., 0, 1] = xy
    rotation[..., 0, 2] = f2 * bx
    rotation[..., 1, 0] = xy
    rotation[..., 1, 1] = 1.0 - f1 * by * by
    rotation[..., 1, 2] = f2 * by
    rotation[..., 2, 0] = -f2 * bx
    rotation[..., 2, 1] = -f2 * by
    rotation[..., 2, 2] = 1.0 - f1 * (bx * bx + by * by)
    return rotation


def _mass_points(lengths: np.ndarray, bends: np.ndarray, disks: int) -> np.ndarray:
    """Disk centers (base disk excluded, tip last) for a batch of bends (B, 3, 2)."""
    batch = bends.shape[0]
    fractions = np.linspace(0.0, 1.0, disks)[1:]
    count = fractions.size
    points = np.empty((batch, 3 * count, 3))
    position = np.zeros((batch, 3))
    rotation = None  # identity for the first segment
    local = np.empty((batch, count, 3))
    for section in range(3):
        bx = bends[:, section, 0]
        by = bends[:, section, 1]
        f1, f2 = _arc_terms(np.hypot(bx, by)[:, None] * fractions)
        arc = lengths[section] * fractions
        radial = arc * fractions * f1
        local[..., 0] = radial * bx[:, None]
        local[..., 1] = radial * by[:, None]
        local[..., 2] = arc * f2
        block = points[:, section * count:(section + 1) * count]
        if rotation is None:
            block[...] = local
        else:
            np.matmul(local, rotation.transpose(0, 2, 1), out=block)
            block += position[:, None, :]
        position = block[:, -1, :].copy()
        bend = _bend_rotation(bx, by)
        rotation = bend if rotation is None else rotation @ bend
    return points


_FD_STEP = 1e-4
_FD_PAIRS = tuple((i, j) for i in range(6) for j in range(i + 1, 6))


def _fd_offsets(with_jacobian: bool) -> np.ndarray:
    """Finite-difference sample offsets: centre, +e_i, -e_i, then pair corners."""
    eye = np.eye(6) * _FD_STEP
    rows = [np.zeros(6)] + list(eye) + list(-eye)
    if with_jacobian:
        for i, j in _FD_PAIRS:
            rows += [eye[i] + eye[j], eye[i] - eye[j], -eye[i] + eye[j], -eye[i] - eye[j]]
    return np.array(rows)


_FD_OFFSETS = {False: _fd_offsets(False), True: _fd_offsets(True)}
_FD_PAIR_INDEX = np.array(_FD_PAIRS)


def _gravity_weights(gravity: "GravityLoad") -> np.ndarray:
    """m_k g for every mass point (base disk excluded, tip last), shape (K, 3)."""
    count = 3 * (gravity.disks_per_segment - 1)
    masses_kg = np.full(count, gravity.disk_mass_g * 1e-3)
    masses_kg[-1] += gravity.tip_mass_g * 1e-3
    return masses_kg[:, None] * np.asarray(gravity.vector_mps2, dtype=float)


def _gravity_terms(bends, lengths: np.ndarray, gravity: "GravityLoad",
                   with_jacobian: bool = False):
    """(V, Q = -dV/db, dQ/db or None) for active gravity, by central differences.

    V = -sum m_k g . x_k(b) over the disk centers and the tip payload (N mm).
    """
    bends = np.asarray(bends, dtype=float).ravel()
    weights = _gravity_weights(gravity)
    step = _FD_STEP
    batch = (bends + _FD_OFFSETS[with_jacobian]).reshape(-1, 3, 2)
    points = _mass_points(lengths, batch, gravity.disks_per_segment)
    potential = -np.einsum("bkx,kx->b", points, weights)
    center, plus, minus = potential[0], potential[1:7], potential[7:13]
    moments = -(plus - minus) / (2.0 * step)
    if not with_jacobian:
        return float(center), moments, None
    hessian = np.diag((plus - 2.0 * center + minus) / step ** 2)
    corners = potential[13:].reshape(-1, 4)
    mixed = (corners[:, 0] - corners[:, 1] - corners[:, 2] + corners[:, 3]) / (4.0 * step ** 2)
    rows, cols = _FD_PAIR_INDEX[:, 0], _FD_PAIR_INDEX[:, 1]
    hessian[rows, cols] = mixed
    hessian[cols, rows] = mixed
    return float(center), moments, -hessian


def gravity_moments(bends, segment_lengths_mm, gravity: GravityLoad | None,
                    with_jacobian: bool = False):
    """Generalized gravity moments Q = -dV/db (6,) in N mm, and optionally dQ/db.

    V = -sum m_k g . x_k(b) over the disk centers and the tip payload.
    """
    if gravity is None or not gravity.active:
        zero = np.zeros(6)
        return (zero, np.zeros((6, 6))) if with_jacobian else zero
    _potential, moments, jacobian = _gravity_terms(
        bends, np.asarray(segment_lengths_mm, dtype=float), gravity, with_jacobian)
    return (moments, jacobian) if with_jacobian else moments


def _arc_terms_scalar(angle: float) -> tuple[float, float]:
    """Scalar version of _arc_terms (much less overhead for single values)."""
    if abs(angle) < 1e-4:
        squared = angle * angle
        return 0.5 - squared / 24.0, 1.0 - squared / 6.0
    return (1.0 - math.cos(angle)) / (angle * angle), math.sin(angle) / angle


def tip_pose(bends, segment_lengths_mm) -> tuple[np.ndarray, np.ndarray]:
    """Tip position (mm) and rotation for segment bends (3, 2).

    Plain-Python arithmetic: this runs once per IK residual evaluation, where
    numpy's per-call overhead on 3-vectors dominates.
    """
    values = np.asarray(bends, dtype=float).ravel().tolist()
    lengths = np.asarray(segment_lengths_mm, dtype=float).ravel().tolist()
    px = py = pz = 0.0
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
    for section in range(3):
        bx, by = values[2 * section], values[2 * section + 1]
        length = lengths[section]
        f1, f2 = _arc_terms_scalar(math.hypot(bx, by))
        lx, ly, lz = length * bx * f1, length * by * f1, length * f2
        px += r00 * lx + r01 * ly + r02 * lz
        py += r10 * lx + r11 * ly + r12 * lz
        pz += r20 * lx + r21 * ly + r22 * lz
        # Segment end rotation (see _bend_rotation), multiplied on the right.
        a00, a01, a02 = 1.0 - f1 * bx * bx, -f1 * bx * by, f2 * bx
        a11, a12 = 1.0 - f1 * by * by, f2 * by
        a20, a21, a22 = -f2 * bx, -f2 * by, 1.0 - f1 * (bx * bx + by * by)
        r00, r01, r02 = (r00 * a00 + r01 * a01 + r02 * a20,
                         r00 * a01 + r01 * a11 + r02 * a21,
                         r00 * a02 + r01 * a12 + r02 * a22)
        r10, r11, r12 = (r10 * a00 + r11 * a01 + r12 * a20,
                         r10 * a01 + r11 * a11 + r12 * a21,
                         r10 * a02 + r11 * a12 + r12 * a22)
        r20, r21, r22 = (r20 * a00 + r21 * a01 + r22 * a20,
                         r20 * a01 + r21 * a11 + r22 * a21,
                         r20 * a02 + r21 * a12 + r22 * a22)
    return (np.array((px, py, pz)),
            np.array(((r00, r01, r02), (r10, r11, r12), (r20, r21, r22))))


def tip_pose_derivatives(bends, segment_lengths_mm,
                         step: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """d tip position / d bends (3, 6) and d tip z-axis / d bends (3, 6).

    Central differences on ``tip_pose`` (smooth, ~0.3 ms in all).
    """
    values = np.asarray(bends, dtype=float).ravel()
    d_position = np.empty((3, 6))
    d_axis = np.empty((3, 6))
    for index in range(6):
        delta = np.zeros(6)
        delta[index] = step
        plus_position, plus_rotation = tip_pose(values + delta, segment_lengths_mm)
        minus_position, minus_rotation = tip_pose(values - delta, segment_lengths_mm)
        d_position[:, index] = (plus_position - minus_position) / (2.0 * step)
        d_axis[:, index] = (plus_rotation[:, 2] - minus_rotation[:, 2]) / (2.0 * step)
    return d_position, d_axis


_MAX_BEND_STEP = 0.3  # rad: largest bend change per Newton step under gravity


def _descent_step(hessian: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Newton step -H^-1 g, with H shifted until positive definite."""
    symmetric = 0.5 * (hessian + hessian.T)
    shift = 0.0
    scale = float(np.max(np.abs(np.diag(symmetric)))) or 1.0
    for _ in range(30):
        try:
            factor = np.linalg.cholesky(symmetric + shift * np.eye(symmetric.shape[0]))
        except np.linalg.LinAlgError:
            shift = max(2.0 * shift, 1e-3 * scale)
            continue
        return -np.linalg.solve(factor.T, np.linalg.solve(factor, gradient))
    return -gradient / scale


def solve_equilibrium(
    segment_lengths_mm,
    tendon_offset_mm: float,
    pulls_mm,
    tension_fixed=None,
    fixed_tensions_N=None,
    tendon_stiffness_N_per_mm: float = 5.0,
    bending_stiffness_Nmm2: float = 500.0,
    pretension_N: float = 5.0,
    minimum_tension_N: float = 0.1,
    gravity: GravityLoad | None = None,
    initial_bends=None,
    with_sensitivity: bool = False,
):
    """Solve the coupled moment balance of all three segments.

    Segment i moment: (EI / L_i) b_i = r * sum of d_j T_j over tendons passing
    through segment i, plus the gravity moment Q_i(b) when ``gravity`` is given.
    Position-controlled tendons have
    T_j = T0 + k (pull_j - r * sum_{i <= owner} d_j . b_i), clamped to the
    minimum tension when slack. Tension-controlled tendons (``tension_fixed``)
    hold ``fixed_tensions_N`` and their motor pull is solved instead.

    The balance is the stationarity condition of the total potential energy
    E(b) = 1/2 b.K.b - sum_j Phi_j(r g_j . b) - r b.G_F^T T_F + V(b), where
    Phi_j' = T_j (C^1 also where a tendon goes slack). E is minimized by Newton
    with a line search (Hessian shifted when gravity makes it indefinite, step
    limited to 0.3 rad with gravity), so slack tendons need no separate
    iteration and the solve always ends in a stable equilibrium. Without
    gravity E is strictly convex: its minimum is the unique solution.
    ``initial_bends`` warm-starts the solve.

    Returns (bends (3, 2), tensions (3, N), pulls (3, N)). With
    ``with_sensitivity`` a fourth item gives the derivatives of the solution
    with respect to the commanded pulls (implicit function theorem on the
    moment balance, slack set held fixed): ``(d bends / d pulls (6, 3N),
    d pulls / d pulls (3N, 3N))``; the second is the identity for
    position-controlled tendons and r G db/dp for tension-controlled ones.
    """
    lengths = np.asarray(segment_lengths_mm, dtype=float)
    r = float(tendon_offset_mm)
    k = float(tendon_stiffness_N_per_mm)
    t0 = float(pretension_N)
    t_min = float(minimum_tension_N)
    pulls = np.asarray(pulls_mm, dtype=float).ravel()
    total = _ROUTING.shape[0]
    fixed = (np.zeros(total, dtype=bool) if tension_fixed is None
             else np.asarray(tension_fixed, dtype=bool).ravel())
    fixed_t = (np.full(total, t0) if fixed_tensions_N is None
               else np.asarray(fixed_tensions_N, dtype=float).ravel())
    stiffness = np.diag(_stiffness_diagonal(lengths, float(bending_stiffness_Nmm2)))
    g = _ROUTING
    free = ~fixed
    with_gravity = gravity is not None and gravity.active
    fixed_moment = r * g[fixed].T @ fixed_t[fixed]
    # Tendon energy Phi(s), s = r g.b: -u^2 / 2k while taut (u = raw tension),
    # continued linearly (slope t_min) once slack, so Phi' = T everywhere.
    slack_start = pulls - (t_min - t0) / k

    def evaluate(b):
        stretch = r * g @ b
        raw = t0 + k * (pulls - stretch)
        taut = free & (raw >= t_min)
        tension = np.where(taut, raw, t_min)
        phi = np.where(raw >= t_min, -raw * raw / (2.0 * k),
                       -t_min * t_min / (2.0 * k) + t_min * (stretch - slack_start))
        energy = 0.5 * b @ stiffness @ b - np.sum(phi[free]) - fixed_moment @ b
        tendon_moment = r * g[free].T @ tension[free] + fixed_moment
        gradient = stiffness @ b - tendon_moment
        hessian = stiffness + k * r * r * g[taut].T @ g[taut]
        if with_gravity:
            potential, moments, d_moments = _gravity_terms(b, lengths, gravity, True)
            energy += potential
            gradient = gradient - moments
            hessian = hessian - d_moments
        scale = 1.0 + float(np.linalg.norm(tendon_moment))
        return energy, gradient, hessian, raw, taut, scale

    bends = (np.zeros(6) if initial_bends is None
             else np.asarray(initial_bends, dtype=float).ravel().copy())
    energy, gradient, hessian, raw, taut, scale = evaluate(bends)
    for _ in range(100):
        norm = float(np.linalg.norm(gradient))
        if norm < 1e-9 * scale:
            break
        step = _descent_step(hessian, gradient)
        if with_gravity:
            largest = float(np.max(np.abs(step)))
            if largest > _MAX_BEND_STEP:
                step *= _MAX_BEND_STEP / largest
        slope = float(gradient @ step)
        alpha = 1.0
        for _halving in range(30):
            trial = bends + alpha * step
            values = evaluate(trial)
            if values[0] <= energy + 1e-4 * alpha * slope:
                break
            # Near the solution E changes less than its rounding error: then
            # accept a step that does not raise E and lowers the residual.
            if (values[0] <= energy + 1e-12 * (1.0 + abs(energy))
                    and np.linalg.norm(values[1]) < norm):
                break
            alpha *= 0.5
        else:
            break  # no further descent possible
        bends = trial
        energy, gradient, hessian, raw, taut, scale = values
    tensions = np.where(fixed, fixed_t, np.where(taut, raw, t_min))
    solved_pulls = np.where(fixed, (fixed_t - t0) / k + r * g @ bends, pulls)
    shape = (SEGMENTS, TENDONS_PER_SEGMENT)
    result = (bends.reshape(3, 2), tensions.reshape(shape), solved_pulls.reshape(shape))
    if not with_sensitivity:
        return result
    d_bends = np.linalg.solve(hessian, (r * k) * (g * taut[:, None]).T)
    d_pulls = np.diag(free.astype(float)) + (r * fixed)[:, None] * (g @ d_bends)
    return result + ((d_bends, d_pulls),)


def pulls_for_tensions(
    bends,
    tensions_N,
    tendon_offset_mm: float,
    tendon_stiffness_N_per_mm: float = 5.0,
    pretension_N: float = 5.0,
) -> np.ndarray:
    """Motor pulls that realize ``tensions_N`` at the given segment bends."""
    bends = np.asarray(bends, dtype=float).ravel()
    tensions = np.asarray(tensions_N, dtype=float).ravel()
    pulls = ((tensions - float(pretension_N)) / float(tendon_stiffness_N_per_mm)
             + float(tendon_offset_mm) * _ROUTING @ bends)
    return pulls.reshape(SEGMENTS, TENDONS_PER_SEGMENT)


def _bracketing_tensions(directions: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """Non-negative tension increases of one segment that produce ``moment``.

    Uses the two adjacent tendons whose directions bracket the moment
    direction; the other tendons get zero. This is the least total extra
    tension, and for three tendons it is the same as the slackest-at-T0 rule.
    """
    count = directions.shape[0]
    extra = np.zeros(count)
    if float(np.hypot(*moment)) < 1e-12:
        return extra
    angles = np.arctan2(directions[:, 1], directions[:, 0])
    order = np.argsort(angles)
    target = float(np.arctan2(moment[1], moment[0]))
    for position in range(count):
        first, second = order[position], order[(position + 1) % count]
        span = (angles[second] - angles[first]) % (2.0 * np.pi)
        if (target - angles[first]) % (2.0 * np.pi) <= span + 1e-12:
            pair = np.column_stack((directions[first], directions[second]))
            values = np.linalg.solve(pair, moment)
            extra[first], extra[second] = np.maximum(values, 0.0)
            return extra
    raise ValueError("Tendon directions do not surround the bend direction.")


def tensions_for_bends(
    bends,
    segment_lengths_mm,
    tendon_offset_mm: float,
    bending_stiffness_Nmm2: float = 500.0,
    pretension_N: float = 5.0,
    gravity: GravityLoad | None = None,
) -> np.ndarray:
    """Tensions that hold ``bends`` with the least extra tension above T0.

    Works from the tip down: segment i's own tendons supply the moment not
    already provided by distal tendons passing through it (or by gravity).
    Only the two tendons that bracket the needed moment direction rise above
    T0; the others stay at T0 (with three tendons: the slackest stays at T0).
    """
    bends = np.asarray(bends, dtype=float).reshape(3, 2)
    lengths = np.asarray(segment_lengths_mm, dtype=float)
    r = float(tendon_offset_mm)
    t0 = float(pretension_N)
    n = TENDONS_PER_SEGMENT
    gravity_part = gravity_moments(bends, lengths, gravity).reshape(3, 2)
    tensions = np.full((SEGMENTS, n), t0)
    for section in (2, 1, 0):
        moment = (float(bending_stiffness_Nmm2) / lengths[section] * bends[section]
                  - gravity_part[section]) / r
        for distal in range(section + 1, SEGMENTS):
            moment -= _DIRECTIONS[n * distal:n * distal + n].T @ tensions[distal]
        tensions[section] = t0 + _bracketing_tensions(
            _DIRECTIONS[n * section:n * section + n], moment)
    return tensions


def bends_for_tensions(
    tensions_N,
    segment_lengths_mm,
    tendon_offset_mm: float,
    bending_stiffness_Nmm2: float = 500.0,
    gravity: GravityLoad | None = None,
) -> np.ndarray:
    """Segment bends produced by given tendon tensions (moment balance)."""
    tensions = np.asarray(tensions_N, dtype=float).ravel()
    if gravity is not None and gravity.active:
        bends, _tensions, _pulls = solve_equilibrium(
            segment_lengths_mm, tendon_offset_mm, np.zeros(tensions.size),
            np.ones(tensions.size, dtype=bool), tensions,
            bending_stiffness_Nmm2=bending_stiffness_Nmm2, gravity=gravity,
        )
        return bends
    moments = float(tendon_offset_mm) * _ROUTING.T @ tensions
    lengths = np.asarray(segment_lengths_mm, dtype=float)
    return (moments / _stiffness_diagonal(lengths, float(bending_stiffness_Nmm2))
            ).reshape(3, 2)


def follower_pulls(
    pulls_mm,
    section: int,
    driven_tendon: int,
    segment_lengths_mm,
    tendon_offset_mm: float,
    tendon_stiffness_N_per_mm: float = 5.0,
    bending_stiffness_Nmm2: float = 500.0,
    pretension_N: float = 5.0,
    minimum_tension_N: float = 0.1,
    gravity: GravityLoad | None = None,
) -> np.ndarray:
    """Pulls when the other tendons of ``section`` are servoed to T0.

    The driven tendon and the other segments' motors stay position-controlled.
    """
    n = TENDONS_PER_SEGMENT
    if section not in range(SEGMENTS) or driven_tendon not in range(n):
        raise ValueError(f"Segment index must be 0-{SEGMENTS - 1} and tendon "
                         f"index 0-{n - 1}.")
    fixed = np.zeros((SEGMENTS, n), dtype=bool)
    fixed[section] = True
    fixed[section, driven_tendon] = False
    _bends, _tensions, pulls = solve_equilibrium(
        segment_lengths_mm, tendon_offset_mm, pulls_mm, fixed,
        np.full((SEGMENTS, n), float(pretension_N)),
        tendon_stiffness_N_per_mm, bending_stiffness_Nmm2,
        pretension_N, minimum_tension_N, gravity,
    )
    return pulls


def forward_kinematics(
    segment_lengths_mm: list[float] | tuple[float, ...] | np.ndarray,
    tendon_offset_mm: float,
    pulls_mm: list[list[float]] | tuple[tuple[float, ...], ...] | np.ndarray,
    disk_radius_mm: float = 14.0,
    disks_per_segment: int = 6,
    samples_per_segment: int = 40,
    tendon_stiffness_N_per_mm: float = 5.0,
    bending_stiffness_Nmm2: float = 500.0,
    pretension_N: float = 5.0,
    minimum_tension_N: float = 0.1,
    gravity: GravityLoad | None = None,
) -> TendonState:
    """Compute the fully coupled three-segment robot from the 3N motor pulls.

    ``pulls_mm`` has shape (3, N) for N tendons per segment.
    Positive pull shortens a tendon. Because distal tendons pass through the
    proximal disks, every pull affects every segment's tension and shape.
    ``gravity`` (base frame) adds the disk and tip-payload weight.
    """
    lengths = np.asarray(segment_lengths_mm, dtype=float)
    pulls = np.asarray(pulls_mm, dtype=float)
    offset = float(tendon_offset_mm)
    disk_radius = float(disk_radius_mm)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("Enter three positive finite segment lengths.")
    n = TENDONS_PER_SEGMENT
    if pulls.shape != (SEGMENTS, n) or not np.all(np.isfinite(pulls)):
        raise ValueError(f"Enter {n} tendon pulls for each of the three segments.")
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("Tendon offset must be a positive finite number.")
    if not np.isfinite(disk_radius) or disk_radius <= offset:
        raise ValueError("Disk radius must be larger than the tendon-hole radius.")
    tendon_stiffness = float(tendon_stiffness_N_per_mm)
    bending_stiffness = float(bending_stiffness_Nmm2)
    pretension = float(pretension_N)
    minimum_tension = float(minimum_tension_N)
    if not np.isfinite(tendon_stiffness) or tendon_stiffness <= 0:
        raise ValueError("Tendon stiffness must be a positive finite number.")
    if not np.isfinite(bending_stiffness) or bending_stiffness <= 0:
        raise ValueError("Backbone bending stiffness EI must be a positive finite number.")
    if not np.isfinite(pretension) or pretension <= 0:
        raise ValueError("Pretension must be a positive finite number.")
    if not np.isfinite(minimum_tension) or minimum_tension <= 0:
        raise ValueError("Minimum tendon tension must be a positive finite number.")
    if pretension < minimum_tension:
        raise ValueError("Pretension must be at least the minimum tendon tension.")
    if not isinstance(disks_per_segment, (int, np.integer)) or not 2 <= disks_per_segment <= 30:
        raise ValueError("Disks per segment must be an integer from 2 to 30.")
    if not isinstance(samples_per_segment, (int, np.integer)) or samples_per_segment < 2:
        raise ValueError("At least two backbone samples per segment are required.")

    bends, tendon_tensions, _ = solve_equilibrium(
        lengths, offset, pulls, None, None,
        tendon_stiffness, bending_stiffness, pretension, minimum_tension, gravity,
    )

    circle_angles = np.linspace(0.0, 2.0 * np.pi, 48)
    circle = np.vstack((np.cos(circle_angles), np.sin(circle_angles)))
    disk_rings: list[np.ndarray] = []
    hole_centers: list[np.ndarray] = []
    tendon_points: list[list[np.ndarray]] = [[] for _ in range(SEGMENTS * n)]
    backbone_parts: list[np.ndarray] = []
    segment_parts: list[np.ndarray] = []
    bend_angles = np.zeros(3)
    bend_directions = np.zeros(3)

    base_position = np.zeros(3)
    base_rotation = np.eye(3)
    for section in range(3):
        bend_xy = bends[section]
        bend_angle = float(np.hypot(*bend_xy))
        bend_direction = float(np.arctan2(bend_xy[1], bend_xy[0])) if bend_angle else 0.0
        bend_angles[section] = bend_angle
        bend_directions[section] = bend_direction

        length = float(lengths[section])
        local_backbone = _arc_points(length, bend_angle, bend_direction,
                                     int(samples_per_segment))
        global_backbone = base_position + local_backbone @ base_rotation.T
        segment_parts.append(global_backbone)
        backbone_parts.append(global_backbone if section == 0 else global_backbone[1:])

        routed = np.flatnonzero(_OWNER >= section)  # tendons passing this segment
        disk_positions = np.linspace(0.0, length, disks_per_segment)
        rings = np.empty((disks_per_segment, circle_angles.size, 3))
        holes = np.empty((disks_per_segment, routed.size, 3))
        for disk_index, arc_position in enumerate(disk_positions):
            angle_along = bend_angle * arc_position / length
            rotation = base_rotation @ _section_rotation(bend_direction, angle_along)
            if bend_angle < 1e-10:
                center_local = np.array((0.0, 0.0, arc_position))
            else:
                radius_factor = length / bend_angle
                center_local = np.array((
                    radius_factor * (1.0 - np.cos(angle_along)) * np.cos(bend_direction),
                    radius_factor * (1.0 - np.cos(angle_along)) * np.sin(bend_direction),
                    radius_factor * np.sin(angle_along),
                ))
            center = base_position + base_rotation @ center_local
            u, v = rotation[:, 0], rotation[:, 1]
            rings[disk_index] = (
                center[None, :]
                + disk_radius * (circle[0, :, None] * u + circle[1, :, None] * v)
            )
            for hole_index, tendon in enumerate(routed):
                holes[disk_index, hole_index] = center + offset * (
                    _DIRECTIONS[tendon, 0] * u + _DIRECTIONS[tendon, 1] * v
                )
        first = 0 if section == 0 else 1
        disk_rings.append(rings[first:])
        hole_centers.append(holes[first:])
        for hole_index, tendon in enumerate(routed):
            tendon_points[tendon].append(holes[first:, hole_index])

        bend_end = _section_rotation(bend_direction, bend_angle)
        base_position = global_backbone[-1]
        base_rotation = base_rotation @ bend_end

    tendon_paths = tuple(
        np.stack([np.vstack(tendon_points[n * section + t]) for t in range(n)])
        for section in range(3)
    )
    backbone = np.vstack(backbone_parts)
    return TendonState(
        backbone_points=backbone,
        segment_points=tuple(segment_parts),
        disk_rings=tuple(disk_rings),
        hole_centers=tuple(hole_centers),
        tendon_paths=tendon_paths,
        tip_position=base_position.copy(),
        tip_direction=base_rotation[:, 2].copy(),
        bend_angles=bend_angles,
        bend_directions=bend_directions,
        tendon_tensions_N=tendon_tensions,
        tip_rotation=base_rotation.copy(),
    )
