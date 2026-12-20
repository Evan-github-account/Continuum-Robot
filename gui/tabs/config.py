"""Config tab: robot geometry, tendon holes, tension coupling and gravity.

All values here are settings: they are used only after Apply, which checks
them, saves them to data/robot_config.json and rebuilds what depends on them.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from core import tendon_model
from core.robot_config import RobotConfig, save_config
from core.tendon_model import (
    MAX_TENDONS_PER_SEGMENT, MIN_TENDONS_PER_SEGMENT, default_segment_offsets_deg,
    forward_kinematics, set_tendon_layout, tendon_angles_deg, tendons_per_segment,
)
from gui.common import GRAVITY_PRESETS, GRAY, floats


class ConfigTab:
    def _build_geometry_tab(self):
        tab = self._tab("Config")
        config = self.config

        box = ttk.LabelFrame(tab, text=" Robot geometry ", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        self.length_vars = []
        for i, value in enumerate(config.segment_lengths_mm):
            var = tk.StringVar(value=f"{value:g}")
            ttk.Label(box, text=f"Segment {i + 1} length (mm)").grid(
                row=i, column=0, sticky="w", padx=(0, 8), pady=2)
            ttk.Entry(box, textvariable=var, width=9, justify="right").grid(
                row=i, column=1, sticky="e", pady=2)
            self.length_vars.append(var)
        self.offset = tk.StringVar(value=f"{config.tendon_offset_mm:g}")
        self.disk_radius = tk.StringVar(value=f"{config.disk_radius_mm:g}")
        self.disks_per_segment = tk.StringVar(value=str(config.disks_per_segment))
        for row, (label, var) in enumerate((("Tendon hole radius (mm)", self.offset),
                                            ("Disk radius (mm)", self.disk_radius)), start=3):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
            ttk.Entry(box, textvariable=var, width=9, justify="right").grid(
                row=row, column=1, sticky="e", pady=2)
        ttk.Label(box, text="Disks per segment").grid(row=5, column=0, sticky="w",
                                                      padx=(0, 8), pady=2)
        ttk.Spinbox(box, textvariable=self.disks_per_segment, from_=2, to=30,
                    width=7).grid(row=5, column=1, sticky="e", pady=2)
        self.pull_limit = tk.StringVar(value=f"{config.pull_limit_mm:g}")
        ttk.Label(box, text="Pull range +/- (mm)").grid(row=6, column=0, sticky="w",
                                                       padx=(0, 8), pady=2)
        ttk.Entry(box, textvariable=self.pull_limit, width=9, justify="right").grid(
            row=6, column=1, sticky="e", pady=2)

        self._build_hole_settings(tab, 1)

        box = ttk.LabelFrame(tab, text=" Tension coupling (demo values) ", padding=8)
        box.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.tension_vars = []
        for row, (label, value) in enumerate((
            ("Tendon stiffness k (N/mm)", config.tendon_stiffness_N_per_mm),
            ("Backbone EI (N mm^2)", config.bending_stiffness_Nmm2),
            ("Pretension T0 (N)", config.pretension_N),
            ("Minimum tension (N)", config.minimum_tension_N),
        )):
            var = tk.StringVar(value=f"{value:g}")
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
            ttk.Entry(box, textvariable=var, width=9, justify="right").grid(
                row=row, column=1, sticky="e", pady=2)
            self.tension_vars.append(var)

        self._build_gravity_settings(tab, 3)

        watched = [*self.length_vars, self.offset, self.disk_radius, self.disks_per_segment,
                   self.pull_limit, self.tendon_count, self.even_offsets, *self.offset_vars,
                   *self.tension_vars, self.mounting, *self.gravity_vars,
                   self.disk_mass, self.tip_mass]
        _frame, _dirty, self._geometry_clean = self._settings_actions(
            tab, 4, self.apply_geometry, self.geometry_defaults, watched)
        self._help(tab, 5,
                   "Apply checks and uses all values on this tab and saves them to\n"
                   "data/robot_config.json (loaded at the next start). Changing the\n"
                   "hole layout resets the pulls and clears the trajectory.\n"
                   "Pull range limits the sliders, the IK and the workspace.\n"
                   "Defaults restores the example robot (and applies it).")

    # ------------------------------------------------------------ tendon holes
    def _build_hole_settings(self, parent, row: int):
        box = ttk.LabelFrame(parent, text=" Tendon holes ", padding=8)
        box.grid(row=row, column=0, sticky="ew", pady=(6, 0))
        self.tendon_count = tk.StringVar(value=str(self.n))
        ttk.Label(box, text="Tendons (holes) per segment").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=2)
        count_box = ttk.Combobox(
            box, textvariable=self.tendon_count, state="readonly", width=5,
            values=[str(v) for v in range(MIN_TENDONS_PER_SEGMENT,
                                          MAX_TENDONS_PER_SEGMENT + 1)])
        count_box.grid(row=0, column=1, columnspan=3, sticky="e", pady=2)
        count_box.bind("<<ComboboxSelected>>", lambda _event: self._toggle_even_offsets())
        current = tuple(tendon_model.SEGMENT_ANGLE_OFFSETS_DEG)
        self.even_offsets = tk.BooleanVar(
            value=bool(np.allclose(current, default_segment_offsets_deg(self.n))))
        ttk.Checkbutton(box, text="Spread segments evenly (360 / 3N deg)",
                        variable=self.even_offsets,
                        command=self._toggle_even_offsets).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(2, 0))
        ttk.Label(box, text="Segment offsets S1 S2 S3 (deg)").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=2)
        self.offset_vars = [tk.StringVar(value=f"{v:g}") for v in current]
        self._offset_entries = []
        for column, var in enumerate(self.offset_vars, start=1):
            entry = ttk.Entry(box, textvariable=var, width=6, justify="right")
            entry.grid(row=2, column=column, padx=(0, 2), pady=2)
            self._offset_entries.append(entry)
        self._toggle_even_offsets()

    def _toggle_even_offsets(self):
        even = self.even_offsets.get()
        if even:
            count = int(self.tendon_count.get())
            for var, value in zip(self.offset_vars, default_segment_offsets_deg(count)):
                var.set(f"{value:g}")
        for entry in self._offset_entries:
            entry.configure(state="disabled" if even else "normal")

    # ------------------------------------------------------------ gravity
    def _build_gravity_settings(self, parent, row: int):
        """Mounting presets + gravity vector, laid out as in the concentric tube robot."""
        config = self.config
        box = ttk.LabelFrame(parent, text=" Gravity (mounting) ", padding=8)
        box.grid(row=row, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(box, text="Mounting").grid(row=0, column=0, sticky="w")
        self.mounting = tk.StringVar(
            value=config.gravity_preset if config.gravity_preset in GRAVITY_PRESETS
            else "Custom")
        ttk.Combobox(box, textvariable=self.mounting, values=list(GRAVITY_PRESETS),
                     state="readonly", width=27).grid(row=0, column=1, columnspan=3,
                                                      sticky="w", padx=2)
        for column, axis in enumerate(("x", "y", "z")):
            ttk.Label(box, text=axis, foreground=GRAY).grid(row=1, column=1 + column)
        ttk.Label(box, text="Gravity (m/s^2)").grid(row=2, column=0, sticky="w", pady=1)
        self.gravity_vars = []
        for column, value in enumerate(config.gravity_mps2):
            var = tk.StringVar(value=f"{value:g}")
            ttk.Entry(box, textvariable=var, width=8, justify="right").grid(
                row=2, column=1 + column, padx=2, pady=1)
            self.gravity_vars.append(var)
        self.disk_mass = tk.StringVar(value=f"{config.disk_mass_g:g}")
        self.tip_mass = tk.StringVar(value=f"{config.tip_mass_g:g}")
        for r, (label, var) in enumerate((("Mass per disk (g)", self.disk_mass),
                                          ("Tip payload (g)", self.tip_mass)), start=3):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(box, textvariable=var, width=8, justify="right").grid(
                row=r, column=1, padx=2, pady=1)
        ttk.Label(box, text=("Base frame: +z = robot axis at the base. Pick a\n"
                             "mounting, or type any gravity vector (Custom).\n"
                             "Disk mass includes its share of the backbone."),
                  foreground=GRAY, justify="left").grid(row=5, column=0, columnspan=4,
                                                        sticky="w", pady=(6, 0))
        self._setting_preset = False
        self.mounting.trace_add("write", lambda *_: self._mounting_preset())
        for var in self.gravity_vars:
            var.trace_add("write", lambda *_: self._mounting_custom())

    def _mounting_preset(self):
        """A preset was chosen: fill the gravity fields (Custom keeps them)."""
        vector = GRAVITY_PRESETS.get(self.mounting.get())
        if vector is None or self._setting_preset:
            return
        self._setting_preset = True
        try:
            for var, value in zip(self.gravity_vars, vector):
                var.set(f"{value:g}")
        finally:
            self._setting_preset = False

    def _mounting_custom(self):
        """Gravity fields edited: show the matching preset, otherwise Custom."""
        if self._setting_preset:
            return
        try:
            vector = tuple(float(var.get()) for var in self.gravity_vars)
        except ValueError:
            return
        name = next((name for name, preset in GRAVITY_PRESETS.items()
                     if preset is not None and np.allclose(vector, preset)), "Custom")
        if name != self.mounting.get():
            self._setting_preset = True
            try:
                self.mounting.set(name)
            finally:
                self._setting_preset = False

    # ------------------------------------------------------------ apply / defaults
    def _config_from_fields(self) -> RobotConfig:
        """The settings typed on this tab (ValueError with a readable message)."""
        try:
            disks = int(self.disks_per_segment.get())
            count = int(self.tendon_count.get())
        except ValueError:
            raise ValueError("Disks per segment must be an integer.") from None
        offsets = None if self.even_offsets.get() else tuple(
            floats(self.offset_vars, "Segment offsets"))
        tension = floats(self.tension_vars, "Tension values")
        offset, disk_radius = floats((self.offset, self.disk_radius), "Hole and disk radius")
        disk_mass, tip_mass = floats((self.disk_mass, self.tip_mass), "Masses")
        pull_limit = floats((self.pull_limit,), "Pull range")[0]
        return RobotConfig(
            segment_lengths_mm=tuple(floats(self.length_vars, "Segment lengths")),
            tendon_offset_mm=offset, disk_radius_mm=disk_radius, disks_per_segment=disks,
            tendon_stiffness_N_per_mm=tension[0], bending_stiffness_Nmm2=tension[1],
            pretension_N=tension[2], minimum_tension_N=tension[3],
            tendons_per_segment=count, segment_angle_offsets_deg=offsets,
            gravity_preset=self.mounting.get(),
            gravity_mps2=tuple(floats(self.gravity_vars, "Gravity")),
            disk_mass_g=disk_mass, tip_mass_g=tip_mass, pull_limit_mm=pull_limit,
        ).validate()

    def apply_geometry(self) -> bool:
        """Apply: check the fields, use them, save them. False = not applied."""
        if self.busy():
            return False
        try:
            config = self._config_from_fields()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=self.root)
            return False
        previous = self.config
        layout_changed = (
            config.tendons_per_segment != previous.tendons_per_segment
            or not np.allclose(self._resolved_offsets(config),
                               tendon_model.SEGMENT_ANGLE_OFFSETS_DEG))
        if layout_changed:
            try:
                set_tendon_layout(config.tendons_per_segment, config.segment_angle_offsets_deg)
            except ValueError as exc:
                messagebox.showerror("Invalid tendon holes", str(exc), parent=self.root)
                return False
        self.config = config
        try:
            # Check the model with the new settings (zero pulls: the sliders
            # still have the old tendon count until they are rebuilt below).
            kwargs = config.model_kwargs()
            forward_kinematics(config.segment_lengths_mm, config.tendon_offset_mm,
                               np.zeros((3, config.tendons_per_segment)),
                               samples_per_segment=2, **kwargs)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.config = previous
            if layout_changed:
                set_tendon_layout(previous.tendons_per_segment,
                                  previous.segment_angle_offsets_deg)
            messagebox.showerror("Invalid settings", str(exc), parent=self.root)
            return False
        if config != previous:
            self.clear_workspace(quiet=True)   # sampled with the old settings
        if layout_changed:
            self.n = tendons_per_segment()
            self.angles = tendon_angles_deg()
            self._build_pull_sliders()
            self.clear_trajectory()
            self._ik_clear()
            self._update_layout_texts()
        elif config.pull_limit_mm != previous.pull_limit_mm:
            self._set_pull_limit(config.pull_limit_mm)
        try:
            save_config(config)
            note = " Saved to data/robot_config.json."
        except OSError as exc:
            messagebox.showwarning("robot_config.json",
                                   f"Settings applied but not saved:\n{exc}",
                                   parent=self.root)
            note = ""
        self._view_limits = None          # refit the 3D view to the new size
        self.refresh()
        self._draw_hole_layout()
        if layout_changed:
            self._trajectory_initial()
            self.status.set(f"Settings applied: {self.n} tendons per segment; "
                            f"pulls reset.{note}")
        else:
            self.status.set(f"Settings applied.{note}")
        return True

    def _set_pull_limit(self, limit: float):
        """New pull range: rescale the sliders and clamp the pulls into it."""
        pulls = np.clip(self._pull_values(), -limit, limit)
        for segment in self.pulls:
            for scale in segment:
                scale.configure(from_=-limit, to=limit)
        self.set_pulls(pulls)

    @staticmethod
    def _resolved_offsets(config: RobotConfig):
        if config.segment_angle_offsets_deg is None:
            return default_segment_offsets_deg(config.tendons_per_segment)
        return config.segment_angle_offsets_deg

    def geometry_defaults(self) -> bool:
        """Defaults: fill in the example robot and apply it."""
        if self.busy():
            return False
        self._fill_geometry_fields(RobotConfig())
        return self.apply_geometry()

    def _fill_geometry_fields(self, config: RobotConfig):
        for var, value in zip(self.length_vars, config.segment_lengths_mm):
            var.set(f"{value:g}")
        self.offset.set(f"{config.tendon_offset_mm:g}")
        self.disk_radius.set(f"{config.disk_radius_mm:g}")
        self.disks_per_segment.set(str(config.disks_per_segment))
        self.pull_limit.set(f"{config.pull_limit_mm:g}")
        for var, value in zip(self.tension_vars, (
                config.tendon_stiffness_N_per_mm, config.bending_stiffness_Nmm2,
                config.pretension_N, config.minimum_tension_N)):
            var.set(f"{value:g}")
        self.tendon_count.set(str(config.tendons_per_segment))
        self.even_offsets.set(config.segment_angle_offsets_deg is None)
        if config.segment_angle_offsets_deg is not None:
            for var, value in zip(self.offset_vars, config.segment_angle_offsets_deg):
                var.set(f"{value:g}")
        self._toggle_even_offsets()
        self.mounting.set(config.gravity_preset)
        for var, value in zip(self.gravity_vars, config.gravity_mps2):
            var.set(f"{value:g}")
        self.disk_mass.set(f"{config.disk_mass_g:g}")
        self.tip_mass.set(f"{config.tip_mass_g:g}")

