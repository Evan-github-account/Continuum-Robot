"""Read and write data/robot_config.json (all settings of the Config tab).

Keys (all optional; a missing file or key means the default):
  segment_lengths_mm        three segment lengths.
  tendon_offset_mm          radius of the tendon holes (distance from the backbone).
  disk_radius_mm            spacer disk radius.
  disks_per_segment         disks per segment (2-30), the base disk included.
  tendon_stiffness_N_per_mm, bending_stiffness_Nmm2, pretension_N, minimum_tension_N
                            tension coupling (demonstration values).
  tendons_per_segment       3 (default) or 4 (up to 6): holes per segment.
  segment_angle_offsets_deg null for the default even spread (360 / (3N)
                            degrees between segments), or three angles.
  gravity_preset            mounting name shown in the Config tab, e.g.
                            "Horizontal, gravity -y", or "Custom".
  gravity_mps2              gravity vector [x, y, z] in m/s^2 in the robot base
                            frame (+z = robot axis at the base); [0, 0, 0] = off.
  disk_mass_g, tip_mass_g   mass per disk and tip payload in grams.
  pull_limit_mm             motor pull range +/- (mm): sliders, IK and workspace.
Keys starting with "_" are comments and are kept when the file is written.
An older robot_config.json in the project folder is read (and then written to
data/) when data/robot_config.json does not exist yet.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass

from core import tendon_model
from core.tendon_ik import PULL_LIMIT_MM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(ROOT, "data", "robot_config.json")
LEGACY_CONFIG_FILE = os.path.join(ROOT, "robot_config.json")
MAX_PULL_LIMIT_MM = 100.0


@dataclass(frozen=True)
class RobotConfig:
    segment_lengths_mm: tuple[float, float, float] = (80.0, 80.0, 80.0)
    tendon_offset_mm: float = 8.0
    disk_radius_mm: float = 14.0
    disks_per_segment: int = 6
    tendon_stiffness_N_per_mm: float = 5.0
    bending_stiffness_Nmm2: float = 500.0
    pretension_N: float = 5.0
    minimum_tension_N: float = 0.1
    tendons_per_segment: int = 3
    segment_angle_offsets_deg: tuple[float, float, float] | None = None
    gravity_preset: str = "No gravity"
    gravity_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    disk_mass_g: float = 2.0
    tip_mass_g: float = 0.0
    pull_limit_mm: float = PULL_LIMIT_MM

    def validate(self) -> "RobotConfig":
        """Raise ValueError with a readable message for invalid values."""
        if (len(self.segment_lengths_mm) != 3
                or not all(_is_number(v) and v > 0 for v in self.segment_lengths_mm)):
            raise ValueError("Segment lengths must be three positive numbers (mm).")
        if not _is_number(self.tendon_offset_mm) or self.tendon_offset_mm <= 0:
            raise ValueError("Tendon hole radius must be a positive number (mm).")
        if not _is_number(self.disk_radius_mm) or self.disk_radius_mm <= self.tendon_offset_mm:
            raise ValueError("Disk radius must be larger than the tendon hole radius.")
        if (isinstance(self.disks_per_segment, bool)
                or not isinstance(self.disks_per_segment, int)
                or not 2 <= self.disks_per_segment <= 30):
            raise ValueError("Disks per segment must be an integer from 2 to 30.")
        for name, value in (("Tendon stiffness k", self.tendon_stiffness_N_per_mm),
                            ("Backbone EI", self.bending_stiffness_Nmm2),
                            ("Pretension T0", self.pretension_N),
                            ("Minimum tension", self.minimum_tension_N)):
            if not _is_number(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number.")
        if self.pretension_N < self.minimum_tension_N:
            raise ValueError("Pretension T0 must be at least the minimum tension.")
        if (isinstance(self.tendons_per_segment, bool)
                or not isinstance(self.tendons_per_segment, int)
                or not tendon_model.MIN_TENDONS_PER_SEGMENT <= self.tendons_per_segment
                <= tendon_model.MAX_TENDONS_PER_SEGMENT):
            raise ValueError(
                f"Tendons per segment must be an integer from "
                f"{tendon_model.MIN_TENDONS_PER_SEGMENT} to "
                f"{tendon_model.MAX_TENDONS_PER_SEGMENT}.")
        offsets = self.segment_angle_offsets_deg
        if offsets is not None and (len(offsets) != 3
                                    or not all(_is_number(v) for v in offsets)):
            raise ValueError("Segment angle offsets must be null or three numbers (deg).")
        if len(self.gravity_mps2) != 3 or not all(_is_number(v) for v in self.gravity_mps2):
            raise ValueError("Gravity must be three numbers [x, y, z] in m/s^2.")
        for name, value in (("Mass per disk", self.disk_mass_g),
                            ("Tip payload", self.tip_mass_g)):
            if not _is_number(value) or value < 0:
                raise ValueError(f"{name} must be a number >= 0 (g).")
        if (not _is_number(self.pull_limit_mm)
                or not 0 < self.pull_limit_mm <= MAX_PULL_LIMIT_MM):
            raise ValueError(f"Pull range must be above 0 and at most "
                             f"{MAX_PULL_LIMIT_MM:g} mm.")
        return self

    def gravity_load(self) -> tendon_model.GravityLoad | None:
        """The gravity load of these settings, or None when it has no effect."""
        load = tendon_model.GravityLoad(self.gravity_mps2, self.disk_mass_g,
                                        self.tip_mass_g, self.disks_per_segment)
        return load if load.active else None

    def model_kwargs(self) -> dict:
        """Keyword arguments shared by forward_kinematics and inverse_kinematics."""
        return dict(
            disk_radius_mm=self.disk_radius_mm,
            disks_per_segment=self.disks_per_segment,
            tendon_stiffness_N_per_mm=self.tendon_stiffness_N_per_mm,
            bending_stiffness_Nmm2=self.bending_stiffness_Nmm2,
            pretension_N=self.pretension_N,
            minimum_tension_N=self.minimum_tension_N,
            gravity=self.gravity_load(),
        )

    def ik_kwargs(self) -> dict:
        """model_kwargs plus the pull range, for inverse_kinematics."""
        return dict(self.model_kwargs(), pull_limit_mm=self.pull_limit_mm)


_FIELDS = RobotConfig.__dataclass_fields__
_TUPLE_KEYS = {"segment_lengths_mm": 3, "segment_angle_offsets_deg": 3, "gravity_mps2": 3}
_INT_KEYS = {"disks_per_segment", "tendons_per_segment"}


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def load_config(path: str | None = None) -> RobotConfig:
    """Parse the config file; raise ValueError with a readable message."""
    if path is None:
        path = CONFIG_FILE if os.path.exists(CONFIG_FILE) else LEGACY_CONFIG_FILE
    if not os.path.exists(path):
        return RobotConfig()
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{name} must contain a JSON object.")
    unknown = sorted(key for key in data if not key.startswith("_") and key not in _FIELDS)
    if unknown:
        raise ValueError(f"Unknown key(s) in {name}: " + ", ".join(unknown))
    values = {}
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key in _TUPLE_KEYS and value is not None:
            if not isinstance(value, list) or len(value) != _TUPLE_KEYS[key]:
                raise ValueError(f"{key} must be a list of {_TUPLE_KEYS[key]} numbers"
                                 + (" or null." if key == "segment_angle_offsets_deg" else "."))
            if not all(_is_number(v) for v in value):
                raise ValueError(f"{key} must contain numbers only.")
            value = tuple(float(v) for v in value)
        elif key in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer.")
        elif key == "gravity_preset":
            if not isinstance(value, str):
                raise ValueError("gravity_preset must be text, e.g. \"Custom\".")
        elif key != "segment_angle_offsets_deg":
            if not _is_number(value):
                raise ValueError(f"{key} must be a number.")
            value = float(value)
        values[key] = value
    try:
        return RobotConfig(**values).validate()
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


def save_config(config: RobotConfig, path: str = CONFIG_FILE) -> None:
    """Write the settings to the config file, keeping its comment keys."""
    data: dict = {}
    for source in (path, LEGACY_CONFIG_FILE):
        if os.path.exists(source):
            try:
                with open(source, encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    data = {key: value for key, value in loaded.items()
                            if key.startswith("_")}
            except (OSError, json.JSONDecodeError):
                data = {}
            break
    for key, value in asdict(config).items():
        data[key] = list(value) if isinstance(value, tuple) else value
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def apply_config(config: RobotConfig) -> None:
    tendon_model.set_tendon_layout(config.tendons_per_segment,
                                   config.segment_angle_offsets_deg)


def load_and_apply(path: str | None = None) -> RobotConfig:
    config = load_config(path)
    apply_config(config)
    return config
