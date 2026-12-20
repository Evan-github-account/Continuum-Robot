"""Shared constants and helpers of the GUI."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")

from core.tendon_model import STANDARD_GRAVITY, tendon_angles_deg  # noqa: E402

SEGMENT_COLORS = ("#d95f02", "#1b9e77", "#7570b3")
TIP_AXIS_COLORS = ("#e41a1c", "#4daf4a", "#377eb8")
GRAVITY_COLOR = "#7a3db8"
TRAJECTORY_COLOR = "#00838f"
GRAY = "#555"
WIRE_LINESTYLES = ("-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 3)))

# Gravity direction in the robot base frame (+Z = robot axis at the base).
# Same names, order and Custom entry as the concentric tube robot simulator;
# "No gravity" is added because this model has no separate load-free switch.
GRAVITY_PRESETS = {
    "No gravity": (0.0, 0.0, 0.0),
    "Pointing up (gravity -z)": (0.0, 0.0, -STANDARD_GRAVITY),
    "Pointing down (gravity +z)": (0.0, 0.0, STANDARD_GRAVITY),
    "Horizontal, gravity +x": (STANDARD_GRAVITY, 0.0, 0.0),
    "Horizontal, gravity -x": (-STANDARD_GRAVITY, 0.0, 0.0),
    "Horizontal, gravity +y": (0.0, STANDARD_GRAVITY, 0.0),
    "Horizontal, gravity -y": (0.0, -STANDARD_GRAVITY, 0.0),
    "Custom": None,
}
IK_MODE_LABELS = {
    "Position (all pulls free)": "position",
    "Tension (unneeded tendons at T0)": "tension",
    "Follower (1 driven tendon per segment)": "follower",
}
IK_TARGET_LABELS = ("Position only", "Position + direction")
TRAJECTORY_SHAPES = ("Line", "Square", "Circle", "Helix")


def default_pulls() -> np.ndarray:
    """Startup pulls: segment s bends toward its tendon s (or tendon s mod N).

    1.5 * cos(tendon angle - that tendon's angle); for three tendons this is
    1.5 / -0.75 / -0.75.
    """
    angles = np.radians(np.array(tendon_angles_deg()))
    n = angles.shape[1]
    toward = angles[np.arange(3), np.arange(3) % n]
    return np.round(1.5 * np.cos(angles - toward[:, None]), 2) + 0.0


def direction_vector(theta_deg: float, phi_deg: float) -> tuple[float, float, float]:
    """Unit vector from theta (from +Z) and phi (azimuth from +X), in degrees."""
    if not 0.0 <= theta_deg <= 180.0:
        raise ValueError("Theta must be between 0 and 180 degrees.")
    theta, phi = math.radians(theta_deg), math.radians(phi_deg)
    return (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi),
            math.cos(theta))


def direction_angles(z_axis) -> tuple[float, float]:
    """(theta, phi) in degrees of a unit vector; phi = 0 along +Z."""
    theta = math.degrees(math.acos(max(-1.0, min(1.0, float(z_axis[2])))))
    phi = math.degrees(math.atan2(z_axis[1], z_axis[0])) if theta > 1e-6 else 0.0
    return theta, phi + 0.0


def entry_row(parent, row: int, label: str, values, width: int = 7) -> list[tk.StringVar]:
    """A label and one entry per value in a grid row; returns the variables."""
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
    variables = []
    for column, value in enumerate(values, start=1):
        var = tk.StringVar(value=str(value))
        ttk.Entry(parent, textvariable=var, width=width, justify="right").grid(
            row=row, column=column, padx=(0, 3), pady=2)
        variables.append(var)
    return variables


def floats(variables, what: str) -> list[float]:
    """Read finite numbers from tk variables (ValueError names `what`)."""
    try:
        values = [float(var.get()) for var in variables]
    except ValueError:
        raise ValueError(f"{what} must be numbers.") from None
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{what} must be finite numbers.")
    return values
