"""Bounded inverse kinematics for the three-segment tendon robot (N tendons each)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from core.tendon_model import (
    SEGMENTS, GravityLoad, TendonState, forward_kinematics, pulls_for_tensions,
    solve_equilibrium, tendons_per_segment, tensions_for_bends, tip_pose,
    tip_pose_derivatives,
)

PULL_LIMIT_MM = 20.0          # default motor pull range +/- (Config tab setting)
# A solution counts as reaching the target within these tolerances.
REACH_POSITION_TOL_MM = 1.0
REACH_DIRECTION_TOL_DEG = 2.0
IK_MODES = ("position", "tension", "follower")


@dataclass(frozen=True)
class IKResult:
    pulls_mm: np.ndarray
    state: TendonState
    position_error_mm: float
    direction_error_deg: float | None
    target_reached: bool
    optimizer_success: bool
    message: str
    mode: str = "position"


def inverse_kinematics(
    segment_lengths_mm: list[float] | tuple[float, ...] | np.ndarray,
    tendon_offset_mm: float,
    target_position_mm: list[float] | tuple[float, ...] | np.ndarray,
    target_direction: list[float] | tuple[float, ...] | np.ndarray | None,
    current_pulls_mm: list[list[float]] | tuple[tuple[float, ...], ...] | np.ndarray,
    disk_radius_mm: float = 14.0,
    disks_per_segment: int = 6,
    match_direction: bool = True,
    tendon_stiffness_N_per_mm: float = 5.0,
    bending_stiffness_Nmm2: float = 500.0,
    pretension_N: float = 5.0,
    minimum_tension_N: float = 0.1,
    mode: str = "position",
    gravity: GravityLoad | None = None,
    pull_limit_mm: float = PULL_LIMIT_MM,
    should_stop=None,
) -> IKResult:
    """Find a bounded 3N-tendon solution near the current actuator setting.

    Modes:
      position - solve all 3N motor positions freely.
      tension  - solve each segment's bend; tendons not needed stay at T0.
      follower - one driven tendon per segment; the others stay at T0.
    Gravity (base frame) is included, so the pulls compensate for sag.
    Every pull stays within +/-pull_limit_mm.
    ``should_stop()`` (optional) is checked between the follower-mode searches:
    when it returns True the best solution so far is returned.
    """
    if not pull_limit_mm > 0:
        raise ValueError("Pull range must be positive.")
    if mode not in IK_MODES:
        raise ValueError(f"IK mode must be one of: {', '.join(IK_MODES)}.")
    lengths = np.asarray(segment_lengths_mm, dtype=float)
    target_position = np.asarray(target_position_mm, dtype=float)
    initial = np.asarray(current_pulls_mm, dtype=float)
    if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
        raise ValueError("Target position must contain three finite values.")
    direction = None
    if match_direction:
        if target_direction is None:
            raise ValueError("Enter a target direction when direction matching is enabled.")
        direction = np.array(target_direction, dtype=float, copy=True)
        if direction.shape != (3,) or not np.all(np.isfinite(direction)):
            raise ValueError("Target direction must contain three finite values.")
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm < 1e-12:
            raise ValueError("Target direction cannot be zero.")
        direction /= direction_norm
    n = tendons_per_segment()
    shape = (SEGMENTS, n)
    if initial.shape != shape or not np.all(np.isfinite(initial)):
        raise ValueError(f"Current pull values must contain {n} pulls per segment.")
    if np.any(np.abs(initial) > pull_limit_mm):
        raise ValueError(f"Current pulls must be within +/-{pull_limit_mm:g} mm.")

    tension_kwargs = dict(
        tendon_stiffness_N_per_mm=tendon_stiffness_N_per_mm,
        bending_stiffness_Nmm2=bending_stiffness_Nmm2,
        pretension_N=pretension_N, minimum_tension_N=minimum_tension_N,
        gravity=gravity,
    )
    # Validate geometry once; IK residual evaluations only need the tip pose.
    initial_state = forward_kinematics(lengths, tendon_offset_mm, initial, disk_radius_mm,
                                       disks_per_segment, samples_per_segment=2,
                                       **tension_kwargs)
    orientation_weight_mm = max(float(np.sum(lengths)) * 0.5, 1.0)
    regularization = 0.03
    limit_weight = 10.0
    initial_bends = np.column_stack((
        initial_state.bend_angles * np.cos(initial_state.bend_directions),
        initial_state.bend_angles * np.sin(initial_state.bend_directions),
    ))
    tendon_t0 = np.full(shape, float(pretension_N))
    # Warm start from the previous evaluation keeps the gravity solve cheap.
    warm = {"bends": initial_bends}

    def equilibrium(commanded: np.ndarray, fixed=None):
        bends, _tensions, pulls = solve_equilibrium(
            lengths, tendon_offset_mm, commanded, fixed,
            None if fixed is None else tendon_t0,
            initial_bends=warm["bends"], **tension_kwargs,
        )
        warm["bends"] = bends
        return pulls, bends

    def sensitivity(commanded: np.ndarray, fixed=None):
        """(d pulls / d commanded (3N, 3N), d bends / d commanded (6, 3N))."""
        *_solution, (d_bends, d_pulls) = solve_equilibrium(
            lengths, tendon_offset_mm, commanded, fixed,
            None if fixed is None else tendon_t0,
            initial_bends=warm["bends"], with_sensitivity=True,
            **tension_kwargs,
        )
        return d_pulls, d_bends

    def pose_residual(pulls: np.ndarray, bends: np.ndarray) -> np.ndarray:
        position, rotation = tip_pose(bends, lengths)
        parts = [position - target_position]
        if direction is not None:
            parts.append(orientation_weight_mm * (rotation[:, 2] - direction))
        parts.append(regularization * (pulls - initial).ravel())
        parts.append(limit_weight * np.maximum(np.abs(pulls) - pull_limit_mm, 0.0).ravel())
        return np.concatenate(parts)

    def pose_jacobian(pulls: np.ndarray, bends: np.ndarray,
                      d_pulls: np.ndarray, d_bends: np.ndarray) -> np.ndarray:
        """Jacobian of pose_residual from d pulls / dx and d bends / dx (chain rule)."""
        d_position, d_axis = tip_pose_derivatives(bends, lengths)
        flat = np.ravel(pulls)
        over = (np.abs(flat) > pull_limit_mm) * np.sign(flat)
        parts = [d_position @ d_bends]
        if direction is not None:
            parts.append(orientation_weight_mm * (d_axis @ d_bends))
        parts.append(regularization * d_pulls)
        parts.append(limit_weight * over[:, None] * d_pulls)
        return np.vstack(parts)

    def solve(x0, mapping, bounds, max_nfev, derivative=None):
        """least_squares on pose_residual(*mapping(x)).

        ``derivative(x)`` -> (d pulls / dx, d bends / dx) gives the exact
        Jacobian (one equilibrium solve instead of one per variable).
        """
        jac = "2-point"
        if derivative is not None:
            def jac(x):
                pulls, bends = mapping(x)
                return pose_jacobian(pulls, bends, *derivative(x))
        # dogbox: with the weak pull regularization, trf crawls along the
        # nearly flat directions (equal pulls of one segment) and stops at
        # max_nfev up to ~10 mm of pull away from the optimum; dogbox converges.
        # The start must lie within the bounds: in tension mode it is the current
        # bend, which can exceed 180 deg per segment (e.g. a robot pointing up that
        # curls over under gravity), so clamp it.
        x0 = np.clip(x0, *bounds)
        result = least_squares(lambda x: pose_residual(*mapping(x)), x0, jac=jac,
                               bounds=bounds, max_nfev=max_nfev, method="dogbox")
        return result, mapping(result.x)[0]

    def tension_pulls(x: np.ndarray):
        tensions = tensions_for_bends(x, lengths, tendon_offset_mm,
                                      bending_stiffness_Nmm2, pretension_N,
                                      gravity=gravity)
        return (pulls_for_tensions(x, tensions, tendon_offset_mm,
                                   tendon_stiffness_N_per_mm, pretension_N),
                x.reshape(3, 2))

    def solve_tension():
        x0 = initial_bends.ravel()
        if np.linalg.norm(x0) < 1e-6:
            # least_squares sizes its first trust region from |x0|; avoid ~1e-17 starts.
            x0 = np.zeros(6)
        return solve(x0, tension_pulls, (-np.pi, np.pi), 250)

    def reaches(bends: np.ndarray) -> bool:
        position, rotation = tip_pose(bends, lengths)
        if np.linalg.norm(position - target_position) > REACH_POSITION_TOL_MM:
            return False
        if direction is None:
            return True
        angle = np.degrees(np.arccos(np.clip(rotation[:, 2] @ direction, -1.0, 1.0)))
        return bool(angle <= REACH_DIRECTION_TOL_DEG)

    if mode == "position":
        result, pulls = solve(initial.ravel(), lambda x: equilibrium(x.reshape(shape)),
                              (-pull_limit_mm, pull_limit_mm), 250,
                              lambda x: sensitivity(x.reshape(shape)))
    elif mode == "tension":
        result, pulls = solve_tension()
    else:
        # x = pull of the driven tendon in each segment (position-controlled);
        # the other tendons of that segment are servoed to T0.
        def solve_driven(driven):
            fixed = np.ones(shape, dtype=bool)
            for s in range(3):
                fixed[s, driven[s]] = False
            warm["bends"] = initial_bends

            columns = [s * n + driven[s] for s in range(3)]

            def commanded_of(x: np.ndarray) -> np.ndarray:
                commanded = np.zeros(shape)
                for s in range(3):
                    commanded[s, driven[s]] = x[s]
                return commanded

            def to_pulls(x: np.ndarray):
                return equilibrium(commanded_of(x), fixed)

            def derivative(x: np.ndarray):
                d_pulls, d_bends = sensitivity(commanded_of(x), fixed)
                return d_pulls[:, columns], d_bends[:, columns]
            x0 = np.array([initial[s, driven[s]] for s in range(3)])
            result, pulls = solve(x0, to_pulls, (-pull_limit_mm, pull_limit_mm), 80,
                                  derivative)
            return result, pulls, warm["bends"]

        # The Tension-mode solution shows which tendons each segment needs
        # (those above T0); try those driven-tendon combinations first and
        # search the rest only if none of them reaches the target. Every
        # follower state is also a Tension-mode state, so when Tension mode
        # cannot reach the target the other combinations cannot either.
        tension_result, _ = solve_tension()
        tension_reaches = reaches(tension_result.x.reshape(3, 2))
        needed = tensions_for_bends(tension_result.x, lengths, tendon_offset_mm,
                                    bending_stiffness_Nmm2, pretension_N, gravity=gravity)
        choices = []
        for s in range(3):
            loaded = np.flatnonzero(needed[s] > float(pretension_N) + 1e-6)
            choices.append(loaded if loaded.size else np.arange(n))
        first = list(itertools.product(*choices))
        rest = [d for d in itertools.product(range(n), repeat=SEGMENTS) if d not in first]
        best = None
        for group in (first, rest) if tension_reaches else (first,):
            for driven in group:
                if best is not None and should_stop is not None and should_stop():
                    break
                candidate = solve_driven(driven)
                if best is None or candidate[0].cost < best[0].cost:
                    best = candidate
            if reaches(best[2]):
                break
        result, pulls = best[0], best[1]

    pulls = np.round(np.clip(pulls, -pull_limit_mm, pull_limit_mm), 2)
    state = forward_kinematics(
        lengths, tendon_offset_mm, pulls, disk_radius_mm, disks_per_segment,
        **tension_kwargs,
    )
    position_error = float(np.linalg.norm(state.tip_position - target_position))
    direction_error = None
    if direction is not None:
        direction_error = float(np.degrees(np.arccos(np.clip(
            np.dot(state.tip_direction, direction), -1.0, 1.0,
        ))))
    reached = (position_error <= REACH_POSITION_TOL_MM
               and (direction_error is None
                    or direction_error <= REACH_DIRECTION_TOL_DEG))
    return IKResult(
        pulls_mm=pulls,
        state=state,
        position_error_mm=position_error,
        direction_error_deg=direction_error,
        target_reached=reached,
        optimizer_success=bool(result.success),
        message=str(result.message),
        mode=mode,
    )
