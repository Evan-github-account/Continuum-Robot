"""Workspace sampling: tip poses for random motor pulls (no GUI)."""
from __future__ import annotations

import numpy as np

from core import tendon_model as tm

# What the samples can be colored by: label -> (key in the sample dict, unit)
COLOR_BY = {
    "Height z": ("z", "mm"),
    "Distance from the axis": ("radius", "mm"),
    "Tip angle theta": ("theta", "deg"),
    "Largest tension": ("max_tension", "N"),
    "Slack tendons": ("slack", "tendons"),
}


def sample_workspace(segment_lengths_mm, tendon_offset_mm, count: int, pull_range_mm: float,
                     seed: int, chunk: int = 0, tendon_stiffness_N_per_mm: float = 5.0,
                     bending_stiffness_Nmm2: float = 500.0, pretension_N: float = 5.0,
                     minimum_tension_N: float = 0.1, gravity: tm.GravityLoad | None = None,
                     **_unused) -> dict:
    """Tip poses of `count` random pull settings (each pull uniform in +/-pull_range_mm).

    The random numbers depend only on (seed, chunk), so a run split into chunks is
    reproducible. Returns arrays: pulls (count, 3, N), tip (count, 3), direction
    (count, 3), theta (deg), radius, z, max_tension (N), slack (number of tendons at
    the minimum tension).
    """
    n = tm.TENDONS_PER_SEGMENT
    rng = np.random.default_rng([int(seed), int(chunk)])
    pulls = rng.uniform(-pull_range_mm, pull_range_mm, (count, tm.SEGMENTS, n))
    tips = np.empty((count, 3))
    directions = np.empty((count, 3))
    max_tension = np.empty(count)
    slack = np.empty(count, dtype=int)
    for k in range(count):
        bends, tensions, _ = tm.solve_equilibrium(
            segment_lengths_mm, tendon_offset_mm, pulls[k], None, None,
            tendon_stiffness_N_per_mm, bending_stiffness_Nmm2, pretension_N,
            minimum_tension_N, gravity)
        position, rotation = tm.tip_pose(bends, segment_lengths_mm)
        tips[k] = position
        directions[k] = rotation[:, 2]
        max_tension[k] = tensions.max()
        slack[k] = int(np.count_nonzero(tensions <= minimum_tension_N + 1e-9))
    theta = np.degrees(np.arccos(np.clip(directions[:, 2], -1.0, 1.0)))
    return dict(pulls=pulls, tip=tips, direction=directions, theta=theta,
                radius=np.hypot(tips[:, 0], tips[:, 1]), z=tips[:, 2].copy(),
                max_tension=max_tension, slack=slack)


def merge(parts: list[dict]) -> dict:
    """Concatenate sample dicts (in order)."""
    if not parts:
        return {}
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
