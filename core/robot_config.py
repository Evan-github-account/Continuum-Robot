"""Read and write robot_config.json (project root).

Keys (all optional; a missing file or key means the default):
  tendons_per_segment       3 (default) or 4 (up to 6): holes per segment.
  segment_angle_offsets_deg null for the default even spread (360 / (3N)
                            degrees between segments), or three angles.
  gravity_preset            mounting name shown in the Geometry tab, e.g.
                            "Horizontal, gravity -y", or "Custom".
  gravity_mps2              gravity vector [x, y, z] in m/s^2 in the robot base
                            frame (+z = robot axis at the base); [0, 0, 0] = off.
  disk_mass_g, tip_mass_g   mass per disk and tip payload in grams.
Keys starting with "_" are comments and are ignored. The Geometry tab's Apply
all settings writes every key (like the concentric tube robot's model.json).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

from core import tendon_model

CONFIG_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "robot_config.json")
_KNOWN_KEYS = {"tendons_per_segment", "segment_angle_offsets_deg", "gravity_preset",
               "gravity_mps2", "disk_mass_g", "tip_mass_g"}


@dataclass(frozen=True)
class RobotConfig:
    tendons_per_segment: int = 3
    segment_angle_offsets_deg: tuple[float, float, float] | None = None
    gravity_preset: str = "No gravity"
    gravity_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    disk_mass_g: float = 2.0
    tip_mass_g: float = 0.0


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def load_config(path: str = CONFIG_FILE) -> RobotConfig:
    """Parse the config file; raise ValueError with a readable message."""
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
    unknown = sorted(key for key in data if not key.startswith("_")
                     and key not in _KNOWN_KEYS)
    if unknown:
        raise ValueError(f"Unknown key(s) in {name}: " + ", ".join(unknown))
    defaults = RobotConfig()
    count = data.get("tendons_per_segment", defaults.tendons_per_segment)
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("tendons_per_segment must be an integer (3 or 4).")
    offsets = data.get("segment_angle_offsets_deg")
    if offsets is not None:
        if (not isinstance(offsets, list) or len(offsets) != 3
                or not all(_is_number(v) for v in offsets)):
            raise ValueError("segment_angle_offsets_deg must be null or three numbers.")
        offsets = tuple(float(v) for v in offsets)
    preset = data.get("gravity_preset", defaults.gravity_preset)
    if not isinstance(preset, str):
        raise ValueError("gravity_preset must be text, e.g. \"Custom\".")
    gravity = data.get("gravity_mps2", list(defaults.gravity_mps2))
    if (not isinstance(gravity, list) or len(gravity) != 3
            or not all(_is_number(v) for v in gravity)):
        raise ValueError("gravity_mps2 must be three numbers [x, y, z] in m/s^2.")
    masses = []
    for key in ("disk_mass_g", "tip_mass_g"):
        value = data.get(key, getattr(defaults, key))
        if not _is_number(value) or value < 0:
            raise ValueError(f"{key} must be a number >= 0.")
        masses.append(float(value))
    return RobotConfig(count, offsets, preset, tuple(float(v) for v in gravity), *masses)


def save_config(config: RobotConfig, path: str = CONFIG_FILE) -> None:
    """Write the settings to the config file, keeping its comment keys."""
    data: dict = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                data = {key: value for key, value in loaded.items()
                        if key.startswith("_")}
        except (OSError, json.JSONDecodeError):
            data = {}
    data["tendons_per_segment"] = int(config.tendons_per_segment)
    data["segment_angle_offsets_deg"] = (
        None if config.segment_angle_offsets_deg is None
        else [float(v) for v in config.segment_angle_offsets_deg])
    data["gravity_preset"] = str(config.gravity_preset)
    data["gravity_mps2"] = [float(v) for v in config.gravity_mps2]
    data["disk_mass_g"] = float(config.disk_mass_g)
    data["tip_mass_g"] = float(config.tip_mass_g)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def apply_config(config: RobotConfig) -> None:
    tendon_model.set_tendon_layout(config.tendons_per_segment,
                                   config.segment_angle_offsets_deg)


def load_and_apply(path: str = CONFIG_FILE) -> RobotConfig:
    config = load_config(path)
    apply_config(config)
    return config
