"""UI for the three-segment disk-spacer continum robot (N tendons per segment)."""
from __future__ import annotations

import csv
import math
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from core import tendon_model
from core.robot_config import CONFIG_FILE, RobotConfig, load_and_apply, save_config
from core.tendon_ik import (
    PULL_LIMIT_MM, REACH_DIRECTION_TOL_DEG, REACH_POSITION_TOL_MM, inverse_kinematics,
)
from core.tendon_model import (
    MAX_TENDONS_PER_SEGMENT, MIN_TENDONS_PER_SEGMENT, STANDARD_GRAVITY, GravityLoad,
    TendonState, default_segment_offsets_deg, follower_pulls, forward_kinematics,
    set_tendon_layout, tendon_angles_deg, tendons_per_segment,
)

SEGMENT_COLORS = ("#d95f02", "#1b9e77", "#7570b3")
TIP_AXIS_COLORS = ("#e41a1c", "#4daf4a", "#377eb8")
GRAVITY_COLOR = "#7a3db8"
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
GRAY = "#555"
IK_MODE_LABELS = {
    "Position (all pulls free)": "position",
    "Tension (unneeded tendons at T0)": "tension",
    "Follower (1 driven tendon per segment)": "follower",
}
IK_TARGET_LABELS = ("Position only", "Position + direction")
TRAJECTORY_SHAPES = ("Line", "Square", "Circle", "Helix")
TRAJECTORY_COLOR = "#00838f"
WIRE_LINESTYLES = ("-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 3)))


def default_pulls() -> np.ndarray:
    """Startup pulls: segment s bends toward its tendon s (or tendon s mod N).

    1.5 * cos(tendon angle - that tendon's angle); for three tendons this is
    1.5 / -0.75 / -0.75.
    """
    angles = np.radians(np.array(tendon_angles_deg()))
    n = angles.shape[1]
    toward = angles[np.arange(3), np.arange(3) % n]
    return np.round(1.5 * np.cos(angles - toward[:, None]), 2) + 0.0


class TendonSimulator:
    def __init__(self, root: tk.Tk, config: RobotConfig | None = None):
        self.root = root
        self.config = config if config is not None else RobotConfig()
        self.n = tendons_per_segment()
        self.angles = tendon_angles_deg()
        self.subtitle_text = tk.StringVar()
        self.inverse_help_text = tk.StringVar()
        self.forward_help_text = tk.StringVar()
        self.traj_note_text = tk.StringVar()
        width = min(1360, root.winfo_screenwidth() - 40)
        height = min(900, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}+10+10")
        root.minsize(min(1100, width), min(680, height))

        panel_frame = ttk.Frame(root)
        panel_frame.pack(side="left", fill="y")
        panel_canvas = tk.Canvas(panel_frame, width=420, highlightthickness=0)
        panel_scrollbar = ttk.Scrollbar(panel_frame, orient="vertical",
                                        command=panel_canvas.yview)
        panel_canvas.configure(yscrollcommand=panel_scrollbar.set)
        panel_canvas.pack(side="left", fill="y", expand=True)
        panel_scrollbar.pack(side="right", fill="y")
        panel = ttk.Frame(panel_canvas, padding=12)
        panel_window = panel_canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda _event: panel_canvas.configure(
            scrollregion=panel_canvas.bbox("all")))
        panel_canvas.bind("<Configure>", lambda event: panel_canvas.itemconfigure(
            panel_window, width=event.width))
        plot_area = ttk.Frame(root, padding=(4, 12, 12, 8))
        plot_area.pack(side="right", fill="both", expand=True)
        plot_tabs = self.plot_tabs = ttk.Notebook(plot_area)
        plot_tabs.pack(fill="both", expand=True)
        plot_panel = ttk.Frame(plot_tabs, padding=(0, 4, 0, 0))
        holes_panel = ttk.Frame(plot_tabs, padding=(0, 4, 0, 0))
        plot_tabs.add(plot_panel, text="3D view")
        plot_tabs.add(holes_panel, text="Disk holes")
        plot_tabs.bind("<<NotebookTabChanged>>", lambda _event: self._draw_hole_layout())
        self.hole_text = tk.StringVar()
        ttk.Label(holes_panel, textvariable=self.hole_text, font=("Consolas", 9),
                  justify="left").pack(side="bottom", anchor="w", pady=(4, 0))
        self.hole_figure = Figure(figsize=(9, 4), dpi=100)
        self.hole_canvas = FigureCanvasTkAgg(self.hole_figure, master=holes_panel)
        self.hole_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        ttk.Label(panel, text="continum robot simulator",
                  font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Label(panel, textvariable=self.subtitle_text,
                  foreground="#555").pack(anchor="w", pady=(0, 10))

        self.control_tabs = ttk.Notebook(panel)
        self.control_tabs.pack(fill="both", expand=True)
        geometry_tab = ttk.Frame(self.control_tabs, padding=6)
        forward_tab = ttk.Frame(self.control_tabs, padding=6)
        inverse_tab = ttk.Frame(self.control_tabs, padding=6)
        trajectory_tab = ttk.Frame(self.control_tabs, padding=6)
        self.control_tabs.add(geometry_tab, text="Geometry")
        self.control_tabs.add(forward_tab, text="Forward")
        self.control_tabs.add(inverse_tab, text="Inverse")
        self.control_tabs.add(trajectory_tab, text="Trajectory")
        self.control_tabs.select(forward_tab)

        geometry = ttk.LabelFrame(geometry_tab, text="Robot geometry", padding=8)
        geometry.pack(fill="x", pady=(0, 8))
        self.length_vars = [tk.StringVar(value="80") for _ in range(3)]
        for i, var in enumerate(self.length_vars):
            ttk.Label(geometry, text=f"Segment {i + 1} length (mm)").grid(
                row=i, column=0, sticky="w", padx=(0, 8), pady=2)
            ttk.Entry(geometry, textvariable=var, width=9, justify="right").grid(
                row=i, column=1, sticky="e", pady=2)

        self.offset = tk.StringVar(value="8")
        self.disk_radius = tk.StringVar(value="14")
        self.disks_per_segment = tk.StringVar(value="6")
        for row, (label, var) in enumerate((
            ("Tendon hole radius (mm)", self.offset),
            ("Disk radius (mm)", self.disk_radius),
        ), start=3):
            ttk.Label(geometry, text=label).grid(row=row, column=0, sticky="w",
                                                padx=(0, 8), pady=2)
            ttk.Entry(geometry, textvariable=var, width=9, justify="right").grid(
                row=row, column=1, sticky="e", pady=2)
        ttk.Label(geometry, text="Disks per segment").grid(
            row=5, column=0, sticky="w", padx=(0, 8), pady=2)
        ttk.Spinbox(geometry, textvariable=self.disks_per_segment, from_=2, to=30,
                    width=7).grid(row=5, column=1, sticky="e", pady=2)
        self._build_hole_settings(geometry_tab)

        tension_box = ttk.LabelFrame(geometry_tab,
                                     text="Tension coupling (editable demo values)",
                                     padding=8)
        tension_box.pack(fill="x", pady=(0, 8))
        self.tension_vars = [
            tk.StringVar(value=value) for value in ("5", "500", "5", "0.1")
        ]
        tension_parameters = (
            ("Tendon stiffness k (N/mm)", self.tension_vars[0]),
            ("Backbone EI (N mm^2)", self.tension_vars[1]),
            ("Pretension T0 (N)", self.tension_vars[2]),
            ("Minimum tension (N)", self.tension_vars[3]),
        )
        for row, (label, var) in enumerate(tension_parameters):
            ttk.Label(tension_box, text=label).grid(row=row, column=0, sticky="w",
                                                   padx=(0, 8), pady=2)
            ttk.Entry(tension_box, textvariable=var, width=9, justify="right").grid(
                row=row, column=1, sticky="e", pady=2)

        self._build_gravity_settings(geometry_tab)

        ttk.Button(geometry_tab, text="Apply all settings",
                   command=self.apply_geometry).pack(fill="x", pady=(4, 0))

        ik_box = ttk.LabelFrame(inverse_tab, text="Inverse kinematics", padding=8)
        ik_box.pack(fill="x", pady=(0, 8))
        self.ik_position_vars = [
            tk.StringVar(value=value) for value in ("20", "15", "238")
        ]
        ttk.Label(ik_box, text="Target XYZ (mm)").grid(row=0, column=0, sticky="w")
        for column, (axis, var) in enumerate(zip("XYZ", self.ik_position_vars), start=1):
            ttk.Label(ik_box, text=axis).grid(row=0, column=column, padx=(4, 0))
            ttk.Entry(ik_box, textvariable=var, width=7, justify="right").grid(
                row=1, column=column, padx=(4, 0), pady=(0, 4))

        self.ik_mode = tk.StringVar(value=next(iter(IK_MODE_LABELS)))
        ttk.Label(ik_box, text="IK mode").grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Combobox(ik_box, textvariable=self.ik_mode, values=list(IK_MODE_LABELS),
                     state="readonly", width=34).grid(
            row=2, column=1, columnspan=3, sticky="w", pady=(4, 0))
        self.ik_target = tk.StringVar(value=IK_TARGET_LABELS[1])
        ttk.Label(ik_box, text="Target").grid(row=3, column=0, sticky="w", pady=(4, 0))
        target_box = ttk.Combobox(ik_box, textvariable=self.ik_target,
                                  values=IK_TARGET_LABELS, state="readonly", width=34)
        target_box.grid(row=3, column=1, columnspan=3, sticky="w", pady=(4, 0))
        target_box.bind("<<ComboboxSelected>>",
                        lambda _event: self._toggle_orientation_fields())
        direction_row = ttk.Frame(ik_box)
        direction_row.grid(row=4, column=0, columnspan=4, sticky="w")
        self.ik_direction_vars = [
            tk.StringVar(value="15"), tk.StringVar(value="45"),
        ]
        self.ik_direction_entries = []
        for column, (label, var) in enumerate(zip(("theta", "phi"),
                                                  self.ik_direction_vars)):
            ttk.Label(direction_row, text=f"{label} (deg)").grid(
                row=0, column=column * 2, sticky="w", pady=(4, 0))
            entry = ttk.Entry(direction_row, textvariable=var, width=7, justify="right")
            entry.grid(row=0, column=column * 2 + 1, padx=(3, 10), pady=(4, 0))
            self.ik_direction_entries.append(entry)
        ttk.Button(ik_box, text="Solve IK", command=self.solve_ik).grid(
            row=5, column=0, columnspan=4, sticky="ew", pady=(6, 2))
        self.ik_status = tk.StringVar(value="Solution starts from the current pulls.")
        ttk.Label(ik_box, textvariable=self.ik_status, foreground="#555",
                  wraplength=340).grid(row=6, column=0, columnspan=4, sticky="w")
        self.ik_pulls_text = tk.StringVar(value="")
        jog_box = ttk.LabelFrame(inverse_tab, text="Jog tip (base frame)", padding=8)
        jog_box.pack(fill="x", pady=(0, 8))
        self.jog_step = tk.StringVar(value="5")
        ttk.Label(jog_box, text="Step (mm)").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(jog_box, textvariable=self.jog_step, from_=0.1, to=50.0,
                    increment=1.0, width=6).grid(row=0, column=1, sticky="w", pady=(0, 4))
        for text, axis, sign, row, column in (
            ("Forward +X", 0, 1, 1, 1), ("Left +Y", 1, 1, 2, 0),
            ("Right -Y", 1, -1, 2, 2), ("Back -X", 0, -1, 3, 1),
            ("Up +Z", 2, 1, 1, 3), ("Down -Z", 2, -1, 3, 3),
        ):
            button = ttk.Button(jog_box, text=text, width=11)
            button.grid(row=row, column=column, padx=(8 if column == 3 else 1, 1), pady=1)
            # Press and hold to keep jogging; release to stop.
            button.bind("<ButtonPress-1>",
                        lambda _event, a=axis, s=sign: self._start_jog(a, s))
            button.bind("<ButtonRelease-1>", lambda _event: self._stop_jog())
            button.bind("<Leave>", lambda _event: self._stop_jog())
            button.bind("<KeyPress-space>",
                        lambda _event, a=axis, s=sign: self.jog_tip(a, s))
        self._jog_job = None
        ttk.Label(jog_box, text=("Moves the target one step from the current tip and\n"
                                 "solves IK with the mode and target settings above.\n"
                                 "Hold a button to keep moving; it stops at release\n"
                                 "or when the target cannot be reached."),
                  foreground="#555", justify="left").grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(inverse_tab, textvariable=self.ik_pulls_text, font=("Consolas", 9),
                  justify="left").pack(anchor="w", pady=(0, 6))
        ttk.Label(
            inverse_tab, textvariable=self.inverse_help_text,
            foreground="#555", justify="left",
        ).pack(anchor="w", pady=(2, 0))

        self._build_trajectory_tab(trajectory_tab)

        pull_header = ttk.Frame(forward_tab)
        pull_header.pack(fill="x", pady=(0, 4))
        ttk.Label(pull_header, text="Tendon pulls (mm)",
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        self.pull_step = tk.StringVar(value="0.5")
        ttk.Label(pull_header, text="Step").pack(side="left", padx=(12, 3))
        ttk.Spinbox(pull_header, textvariable=self.pull_step, from_=0.01, to=10.0,
                    increment=0.1, width=6).pack(side="left")
        mode_box = ttk.LabelFrame(forward_tab, text="Control mode", padding=(6, 3))
        mode_box.pack(fill="x", pady=(0, 6))
        self.control_mode = tk.StringVar(value="position")
        ttk.Radiobutton(
            mode_box, text="Position control (other motors hold position)",
            variable=self.control_mode, value="position",
        ).pack(anchor="w")
        ttk.Radiobutton(
            mode_box, text="Tension follower (other tendons hold T0)",
            variable=self.control_mode, value="follower",
        ).pack(anchor="w")
        self.segment_tabs = ttk.Notebook(forward_tab)
        self.segment_tabs.pack(fill="x", expand=True)
        self.pulls: list[list[tk.Scale]] = []
        self._setting_ik = False
        self._build_pull_sliders()

        ttk.Button(forward_tab, text="Reset pulls", command=self.reset_pulls).pack(
            fill="x", pady=(8, 10))
        ttk.Label(
            forward_tab, textvariable=self.forward_help_text,
            foreground="#555", justify="left",
        ).pack(anchor="w", pady=(2, 0))
        self._update_layout_texts()
        self._build_plot_panel(plot_panel)

    def _build_pull_sliders(self) -> None:
        """(Re)build the per-segment pull sliders for the current tendon layout."""
        for tab in self.segment_tabs.tabs():
            self.segment_tabs.nametowidget(tab).destroy()
        self.pulls = []
        # Tk Scale commands fire at idle time after programmatic set(); remember
        # those values so they are not mistaken for user-driven changes.
        self._programmatic: dict[tuple[int, int], float] = {}
        startup_pulls = default_pulls()
        for section in range(3):
            tab = ttk.Frame(self.segment_tabs, padding=(5, 6))
            self.segment_tabs.add(tab, text=f"Segment {section + 1}")
            ttk.Label(
                tab, text=f"Segment {section + 1}",
                foreground=SEGMENT_COLORS[section], font=("Segoe UI", 10, "bold"),
            ).pack(anchor="w", pady=(0, 3))
            scales = []
            for tendon, angle in enumerate(self.angles[section]):
                row = ttk.Frame(tab)
                row.pack(fill="x", pady=2)
                ttk.Label(row, text=f"Tendon {tendon + 1} ({angle:g}\N{DEGREE SIGN})",
                          width=16).pack(side="left")
                tk.Button(
                    row, text="-", width=2, repeatdelay=400, repeatinterval=80,
                    command=lambda s=section, t=tendon: self.jog_pull(s, t, -1),
                ).pack(side="left", padx=(0, 2))
                scale = tk.Scale(
                    row, from_=-PULL_LIMIT_MM, to=PULL_LIMIT_MM, resolution=0.01,
                    orient="horizontal", length=180, showvalue=True,
                    command=lambda _v, s=section, t=tendon: self._on_pull_change(s, t),
                )
                scale.set(startup_pulls[section][tendon])
                if scale.get() != 0.0:
                    self._programmatic[(section, tendon)] = scale.get()
                scale.pack(side="left", fill="x", expand=True)
                tk.Button(
                    row, text="+", width=2, repeatdelay=400, repeatinterval=80,
                    command=lambda s=section, t=tendon: self.jog_pull(s, t, 1),
                ).pack(side="left", padx=(2, 0))
                scales.append(scale)
            self.pulls.append(scales)

    def _build_gravity_settings(self, parent: ttk.Frame) -> None:
        """Mounting presets + gravity vector, laid out as in the concentric tube robot."""
        config = self.config
        box = ttk.LabelFrame(parent, text="Gravity (mounting)", padding=8)
        box.pack(fill="x", pady=(0, 8))
        ttk.Label(box, text="Mounting").grid(row=0, column=0, sticky="w")
        self.mounting = tk.StringVar(
            value=config.gravity_preset if config.gravity_preset in GRAVITY_PRESETS
            else "Custom")
        mounting_box = ttk.Combobox(box, textvariable=self.mounting,
                                    values=list(GRAVITY_PRESETS), state="readonly", width=27)
        mounting_box.grid(row=0, column=1, columnspan=3, sticky="w", padx=2)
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
        for row, (label, var) in enumerate((
            ("Mass per disk (g)", self.disk_mass),
            ("Tip payload (g)", self.tip_mass),
        ), start=3):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", pady=1)
            ttk.Entry(box, textvariable=var, width=8, justify="right").grid(
                row=row, column=1, padx=2, pady=1)
        ttk.Label(
            box,
            text=("Base frame: +z = robot axis at the base (the 3D view's\n"
                  "z axis). Pick a mounting, or type any gravity vector\n"
                  "(Custom). Disk mass includes its share of the backbone.\n"
                  "IK compensates for the sag. Saved with Apply all settings."),
            foreground=GRAY, justify="left",
        ).grid(row=5, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self._setting_preset = False
        self.mounting.trace_add("write", lambda *_: self._mounting_preset())
        for var in self.gravity_vars:
            var.trace_add("write", lambda *_: self._mounting_custom())

    def _mounting_preset(self) -> None:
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

    def _mounting_custom(self) -> None:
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

    def _build_hole_settings(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Tendon holes", padding=8)
        box.pack(fill="x", pady=(0, 8))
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
        even = np.allclose(current, default_segment_offsets_deg(self.n))
        self.even_offsets = tk.BooleanVar(value=even)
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
        ttk.Label(box, text=("Applied with Apply all settings and saved to\n"
                             "robot_config.json. Changing the layout resets\n"
                             "the pulls and clears the trajectory."),
                  foreground="#555", justify="left").grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self._toggle_even_offsets()

    def _toggle_even_offsets(self) -> None:
        even = self.even_offsets.get()
        if even:
            count = int(self.tendon_count.get())
            for var, value in zip(self.offset_vars, default_segment_offsets_deg(count)):
                var.set(f"{value:g}")
        for entry in self._offset_entries:
            entry.configure(state="disabled" if even else "normal")

    def _layout_values(self) -> tuple[int, tuple[float, float, float] | None]:
        count = int(self.tendon_count.get())
        if self.even_offsets.get():
            return count, None
        try:
            offsets = tuple(float(var.get()) for var in self.offset_vars)
        except ValueError:
            raise ValueError("Segment offsets must be numbers (deg).") from None
        return count, offsets

    def _update_layout_texts(self) -> None:
        n, total = self.n, 3 * self.n
        self.root.title(f"continum robot simulator - 3 segments, {total} coupled tendons")
        self.subtitle_text.set(f"3 segments · {3 * n} / {2 * n} / {n}-hole disks · "
                               f"{total} coupled tendons")
        self.inverse_help_text.set(
            f"Position: all {total} motor positions are free.\n"
            "Tension: any bend direction; only the tendons needed\n"
            "rise above T0, the others stay at pretension T0.\n"
            "Follower: one driven tendon per segment, the others\n"
            "hold T0 (fewer reachable poses than Tension mode).\n"
            "theta is measured from +Z; phi is the azimuth from +X.")
        offsets = " / ".join(f"{v:g}" for v in tendon_model.SEGMENT_ANGLE_OFFSETS_DEG)
        self.forward_help_text.set(
            "Fully coupled: distal tendons pass through proximal\n"
            "disks, so every pull changes all tensions and segments.\n"
            f"Disk holes: S1 = {3 * n}, S2 = {2 * n}, S3 = {n} "
            f"(offsets {offsets}\u00b0).\n"
            "Tension follower: the moved tendon is driven; the other\n"
            "tendons in that segment hold T0 (sliders follow); other\n"
            "segments' motors hold position.\n"
            "Minimum tension prevents slack in this model.\n"
            "Gravity and hole count: see the Geometry tab.\n"
            "Friction and other external loads are not modeled.")
        self.traj_note_text.set(
            "Each point is solved from the previous solution, so the\n"
            "pulls change smoothly. The run starts from the current\n"
            "pulls. Geometry, tension and gravity come from the\n"
            f"Geometry tab. Export CSV lists the {total} motor pulls per point.")

    def _apply_layout(self) -> bool:
        """Switch the tendon layout if the Geometry fields changed it.

        Returns True when the layout changed. Raises ValueError on bad input.
        """
        count, offsets = self._layout_values()
        resolved = (default_segment_offsets_deg(count) if offsets is None else offsets)
        if (count == self.n and np.allclose(
                resolved, tendon_model.SEGMENT_ANGLE_OFFSETS_DEG)):
            return False
        previous = (self.n, tuple(tendon_model.SEGMENT_ANGLE_OFFSETS_DEG))
        # Stop a running trajectory first: its solver uses the module layout.
        self.stop_trajectory(quiet=True)
        try:
            set_tendon_layout(count, offsets)
        except ValueError:
            set_tendon_layout(*previous)
            raise
        self.n = tendons_per_segment()
        self.angles = tendon_angles_deg()
        self._build_pull_sliders()
        self.clear_trajectory()
        self.ik_pulls_text.set("")
        self.ik_status.set("Solution starts from the current pulls.")
        self._update_layout_texts()
        return True

    def _build_plot_panel(self, plot_panel: ttk.Frame) -> None:
        self.figure = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.figure.add_subplot(projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_panel)
        self._view_limits: tuple[tuple[float, float], ...] | None = None
        self._default_view_limits: tuple[tuple[float, float], ...] | None = None
        self._view_angles = (22.0, -55.0)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        # Pack bottom rows first so the readout stays visible on short screens.
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(plot_panel, textvariable=self.status, foreground="#555").pack(
            side="bottom", anchor="w", pady=(2, 0))
        self.readout = tk.StringVar()
        ttk.Label(plot_panel, textvariable=self.readout, font=("Consolas", 10),
                  justify="left").pack(side="bottom", anchor="w", pady=(6, 0))
        self.pose_text = tk.StringVar()
        tk.Label(plot_panel, textvariable=self.pose_text, font=("Consolas", 13, "bold"),
                 foreground="#0d47a1", background="#e3f2fd", justify="left",
                 anchor="w", padx=8, pady=4, relief="groove").pack(
            side="top", fill="x", pady=(0, 4))
        view_controls = ttk.Frame(plot_panel)
        view_controls.pack(side="bottom", anchor="w", pady=(2, 2))
        ttk.Button(view_controls, text="Zoom +", width=9,
                   command=lambda: self._zoom(0.8)).pack(side="left", padx=2)
        ttk.Button(view_controls, text="Zoom -", width=9,
                   command=lambda: self._zoom(1.25)).pack(side="left", padx=2)
        ttk.Button(view_controls, text="Reset view", width=10,
                   command=self.reset_view).pack(side="left", padx=2)
        ttk.Label(view_controls, text="Scroll to zoom; drag to rotate",
                  foreground="#555").pack(side="left", padx=6)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self._toggle_orientation_fields()
        self._refresh()
        self._draw_hole_layout()
        self._trajectory_defaults()

    # ------------------------------------------------------------ trajectory
    def _build_trajectory_tab(self, tab: ttk.Frame) -> None:
        self.traj_path: np.ndarray | None = None
        self.traj_traced: list[np.ndarray] = []
        self.traj_results: list = []
        self.traj_start_pulls: np.ndarray | None = None
        self._traj_job = None
        self._traj_stop: threading.Event | None = None

        def entry_row(parent, row, label, values, width=7):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                               padx=(0, 6), pady=2)
            variables = []
            for column, value in enumerate(values, start=1):
                var = tk.StringVar(value=str(value))
                ttk.Entry(parent, textvariable=var, width=width, justify="right").grid(
                    row=row, column=column, padx=(0, 3), pady=2)
                variables.append(var)
            return variables

        box = ttk.LabelFrame(tab, text="Tip path", padding=8)
        box.pack(fill="x", pady=(0, 6))
        ttk.Label(box, text="Shape").grid(row=0, column=0, sticky="w")
        self.traj_shape = tk.StringVar(value=TRAJECTORY_SHAPES[2])
        shape_box = ttk.Combobox(box, textvariable=self.traj_shape, state="readonly",
                                 values=TRAJECTORY_SHAPES, width=10)
        shape_box.grid(row=0, column=1, sticky="w", padx=2)
        shape_box.bind("<<ComboboxSelected>>", lambda _event: self._toggle_traj_shape())

        self.traj_frames: dict[str, ttk.Frame] = {}
        for name in TRAJECTORY_SHAPES:
            frame = ttk.Frame(box)
            frame.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
            self.traj_frames[name] = frame
        tilt_note = "Tilt 0 = shape in a plane normal to +Z"
        frame = self.traj_frames["Line"]
        self.traj_line_start = entry_row(frame, 0, "Start X Y Z (mm)", (0, 0, 0))
        self.traj_line_end = entry_row(frame, 1, "End X Y Z (mm)", (0, 0, 0))
        self.traj_line_back = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Go and come back",
                        variable=self.traj_line_back).grid(row=2, column=0, sticky="w")
        frame = self.traj_frames["Square"]
        self.traj_square_center = entry_row(frame, 0, "Center X Y Z (mm)", (0, 0, 0))
        self.traj_square_side = entry_row(frame, 1, "Side length (mm)", (30,))
        self.traj_square_tilt = entry_row(frame, 2, "Tilt about X (deg)", (0,))
        ttk.Label(frame, text=tilt_note, foreground="#555").grid(
            row=3, column=0, columnspan=4, sticky="w")
        frame = self.traj_frames["Circle"]
        self.traj_circle_center = entry_row(frame, 0, "Center X Y Z (mm)", (0, 0, 0))
        self.traj_circle_radius = entry_row(frame, 1, "Radius (mm)", (15,))
        self.traj_circle_tilt = entry_row(frame, 2, "Tilt about X (deg)", (0,))
        ttk.Label(frame, text=tilt_note, foreground="#555").grid(
            row=3, column=0, columnspan=4, sticky="w")
        frame = self.traj_frames["Helix"]
        self.traj_helix_center = entry_row(frame, 0, "Bottom center X Y Z", (0, 0, 0))
        self.traj_helix_radius = entry_row(frame, 1, "Radius (mm)", (12,))
        self.traj_helix_pitch = entry_row(frame, 2, "Pitch (mm / turn)", (8,))
        self.traj_helix_turns = entry_row(frame, 3, "Turns", (2,))
        self.traj_helix_tilt = entry_row(frame, 4, "Axis tilt about X (deg)", (0,))

        common = ttk.Frame(box)
        common.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.traj_points = entry_row(common, 0, "Number of points", (40,))
        ttk.Label(common, text="IK mode").grid(row=1, column=0, sticky="w", pady=2)
        self.traj_mode = tk.StringVar(value=next(iter(IK_MODE_LABELS)))
        ttk.Combobox(common, textvariable=self.traj_mode, values=list(IK_MODE_LABELS),
                     state="readonly", width=34).grid(row=2, column=0, columnspan=4,
                                                      sticky="w", pady=2)
        self.traj_use_direction = tk.BooleanVar(value=False)
        ttk.Checkbutton(common, text="Keep tip direction constant",
                        variable=self.traj_use_direction,
                        command=self._toggle_traj_direction).grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.traj_direction = entry_row(common, 4, "   theta, phi (deg)", (0, 0))
        self._traj_direction_entries = [
            widget for widget in common.grid_slaves(row=4)
            if isinstance(widget, ttk.Entry)
        ]

        buttons = ttk.Frame(tab)
        buttons.pack(fill="x", pady=(2, 4))
        for index, (text, command) in enumerate((
            ("Use current tip", self._trajectory_defaults),
            ("Preview path", self.preview_trajectory),
            ("Run", self.run_trajectory),
            ("Stop", self.stop_trajectory),
            ("Replay", self.replay_trajectory),
            ("Pull plot", self.plot_trajectory),
            ("Clear", self.clear_trajectory),
            ("Export CSV", self.export_trajectory),
        )):
            ttk.Button(buttons, text=text, command=command).grid(
                row=index // 3, column=index % 3, sticky="ew", padx=2, pady=2)
        for column in range(3):
            buttons.columnconfigure(column, weight=1)
        self.traj_summary = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.traj_summary, font=("Consolas", 9),
                  justify="left").pack(anchor="w", pady=(4, 0))
        ttk.Label(
            tab, textvariable=self.traj_note_text,
            foreground="#555", justify="left",
        ).pack(anchor="w", pady=(6, 0))
        self._toggle_traj_shape()
        self._toggle_traj_direction()

    def _toggle_traj_shape(self) -> None:
        for name, frame in self.traj_frames.items():
            if name == self.traj_shape.get():
                frame.grid()
            else:
                frame.grid_remove()

    def _toggle_traj_direction(self) -> None:
        state = "normal" if self.traj_use_direction.get() else "disabled"
        for entry in self._traj_direction_entries:
            entry.configure(state=state)

    def _trajectory_defaults(self) -> None:
        """Center the trajectory fields on the current tip pose."""
        try:
            state, _sag = self._compute_state()
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
            return
        tip = state.tip_position

        def put(variables, values):
            for var, value in zip(variables, values):
                var.set(f"{value:.1f}")

        put(self.traj_circle_center, tip)
        put(self.traj_square_center, tip)
        put(self.traj_helix_center, tip + np.array((0.0, 0.0, -8.0)))
        put(self.traj_line_start, tip + np.array((-15.0, 0.0, 0.0)))
        put(self.traj_line_end, tip + np.array((15.0, 0.0, -5.0)))
        z_axis = state.tip_rotation[:, 2]
        theta = math.degrees(math.acos(max(-1.0, min(1.0, z_axis[2]))))
        phi = math.degrees(math.atan2(z_axis[1], z_axis[0])) if theta > 1e-6 else 0.0
        put(self.traj_direction, (theta, phi))

    def _make_trajectory(self) -> np.ndarray:
        def floats(variables):
            return np.array([float(var.get()) for var in variables])

        def tilted(local, tilt_vars):
            angle = math.radians(float(tilt_vars[0].get()))
            rotation = np.array(((1.0, 0.0, 0.0),
                                 (0.0, math.cos(angle), -math.sin(angle)),
                                 (0.0, math.sin(angle), math.cos(angle))))
            return local @ rotation.T

        count = int(float(self.traj_points[0].get()))
        if count < 2:
            raise ValueError("Number of points must be at least 2.")
        shape = self.traj_shape.get()
        if shape == "Circle":
            radius = float(self.traj_circle_radius[0].get())
            t = np.linspace(0.0, 2.0 * np.pi, count)
            local = np.column_stack((radius * np.cos(t), radius * np.sin(t),
                                     np.zeros(count)))
            return floats(self.traj_circle_center) + tilted(local, self.traj_circle_tilt)
        if shape == "Square":
            half = 0.5 * float(self.traj_square_side[0].get())
            corners = np.array(((-half, -half), (half, -half), (half, half),
                                (-half, half), (-half, -half)))
            u = np.linspace(0.0, 4.0, count)
            side = np.minimum(u.astype(int), 3)
            xy = corners[side] + (u - side)[:, None] * (corners[side + 1] - corners[side])
            local = np.column_stack((xy, np.zeros(count)))
            return floats(self.traj_square_center) + tilted(local, self.traj_square_tilt)
        if shape == "Helix":
            radius = float(self.traj_helix_radius[0].get())
            pitch = float(self.traj_helix_pitch[0].get())
            turns = float(self.traj_helix_turns[0].get())
            t = np.linspace(0.0, 2.0 * np.pi * turns, count)
            local = np.column_stack((radius * np.cos(t), radius * np.sin(t),
                                     pitch * t / (2.0 * np.pi)))
            return floats(self.traj_helix_center) + tilted(local, self.traj_helix_tilt)
        start, end = floats(self.traj_line_start), floats(self.traj_line_end)
        if self.traj_line_back.get():
            s = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * np.pi, count))
        else:
            s = np.linspace(0.0, 1.0, count)
        return start + s[:, None] * (end - start)

    def _traj_direction_vector(self) -> tuple[float, float, float] | None:
        if not self.traj_use_direction.get():
            return None
        theta_deg, phi_deg = (float(var.get()) for var in self.traj_direction)
        if not 0.0 <= theta_deg <= 180.0:
            raise ValueError("Theta must be between 0 and 180 degrees.")
        theta, phi = math.radians(theta_deg), math.radians(phi_deg)
        return (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi),
                math.cos(theta))

    def preview_trajectory(self) -> None:
        try:
            self.traj_path = self._make_trajectory()
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Trajectory", str(exc), parent=self.root)
            return
        self.traj_traced = []
        self._refresh()
        self.status.set(f"Trajectory preview: {len(self.traj_path)} points.")

    def run_trajectory(self) -> None:
        try:
            path = self._make_trajectory()
            direction = self._traj_direction_vector()
            lengths, offset, disk_radius, disks = self._geometry_values()
            tendon_stiffness, bending_stiffness, pretension, minimum_tension = (
                self._tension_values()
            )
            gravity = self._gravity_load(disks)
        except (ValueError, TypeError, KeyError) as exc:
            messagebox.showerror("Trajectory", str(exc), parent=self.root)
            return
        self.stop_trajectory(quiet=True)
        self.traj_path = path
        self.traj_traced, self.traj_results = [], []
        self.traj_direction_used = direction
        self.traj_start_pulls = np.asarray(self._pull_values())
        self.traj_mode_used = self.traj_mode.get()
        self.traj_summary.set("")
        kwargs = dict(
            match_direction=direction is not None,
            tendon_stiffness_N_per_mm=tendon_stiffness,
            bending_stiffness_Nmm2=bending_stiffness,
            pretension_N=pretension, minimum_tension_N=minimum_tension,
            mode=IK_MODE_LABELS[self.traj_mode_used], gravity=gravity,
        )
        stop = self._traj_stop = threading.Event()
        output: list = []
        errors: dict = {}
        start_pulls = self.traj_start_pulls.copy()
        self._traj_t0 = time.perf_counter()

        def work():
            pulls = start_pulls
            try:
                for target in path:
                    if stop.is_set():
                        return
                    result = inverse_kinematics(lengths, offset, target, direction, pulls,
                                                disk_radius, disks, **kwargs)
                    output.append(result)
                    pulls = result.pulls_mm
            except Exception as exc:  # reported in the GUI thread
                errors["error"] = exc

        worker = threading.Thread(target=work, daemon=True)
        worker.start()

        def poll():
            new = output[len(self.traj_results):]
            if new:
                self.traj_results.extend(new)
                self._show_traj_point(len(self.traj_results) - 1)
                done = len(self.traj_results)
                reached = sum(r.target_reached for r in self.traj_results)
                self.status.set(
                    f"Trajectory: point {done}/{len(path)}  error "
                    f"{new[-1].position_error_mm:.3f} mm  reached {reached}/{done}")
            if worker.is_alive() or len(self.traj_results) < len(output):
                self._traj_job = self.root.after(60, poll)
                return
            self._traj_job = None
            self._traj_stop = None
            self._trajectory_summary()
            if "error" in errors:
                messagebox.showerror("Trajectory", str(errors["error"]), parent=self.root)

        self._traj_job = self.root.after(60, poll)
        self.status.set(f"Trajectory: solving {len(path)} points...")

    def _show_traj_point(self, index: int) -> None:
        """Show trajectory solution `index` on the sliders and in the 3D view."""
        result = self.traj_results[index]
        self.traj_traced = [r.state.tip_position for r in self.traj_results[:index + 1]]
        self._setting_ik = True
        try:
            for section, values in enumerate(result.pulls_mm):
                for tendon, value in enumerate(values):
                    self._set_scale(section, tendon, float(value))
        finally:
            self._setting_ik = False
        self._refresh()

    def _trajectory_summary(self) -> None:
        results = self.traj_results
        if not results:
            return
        tips = np.array([r.state.tip_position for r in results])
        diff = tips - self.traj_path[:len(results)]
        error = np.linalg.norm(diff, axis=1)
        pulls = np.array([np.asarray(r.pulls_mm) for r in results]).reshape(len(results), -1)
        previous = np.vstack((self.traj_start_pulls.reshape(1, -1), pulls[:-1]))
        step = np.abs(pulls - previous)
        lines = [
            f"Reached         : {sum(r.target_reached for r in results)}/{len(results)}"
            f" points ({self.traj_mode_used.split(' (')[0]})",
            f"Position RMSE   : {math.sqrt(np.mean(error ** 2)):.3f} mm",
            f"Max pos error   : {error.max():.3f} mm",
        ]
        if self.traj_direction_used is not None:
            angles = np.array([r.direction_error_deg or 0.0 for r in results])
            lines.append(f"Max dir error   : {angles.max():.2f} deg")
        lines += [
            f"Max pull        : {np.abs(pulls).max():.2f} mm",
            f"Max pull step   : {step[1:].max() if len(step) > 1 else 0.0:.2f} mm"
            f" (first move {step[0].max():.2f} mm)",
            f"Solve time      : {time.perf_counter() - self._traj_t0:.1f} s",
        ]
        self.traj_summary.set("\n".join(lines))
        self.status.set("Trajectory finished.")

    def stop_trajectory(self, quiet: bool = False) -> None:
        if self._traj_stop is not None:
            self._traj_stop.set()
            self._traj_stop = None
        if self._traj_job is not None:
            self.root.after_cancel(self._traj_job)
            self._traj_job = None
            if not quiet:
                self._trajectory_summary()
                self.status.set("Trajectory stopped.")

    def replay_trajectory(self) -> None:
        if not self.traj_results:
            messagebox.showinfo("Replay", "Run a trajectory first.", parent=self.root)
            return
        self.stop_trajectory(quiet=True)

        def step(index):
            if index >= len(self.traj_results):
                self._traj_job = None
                self.status.set("Replay finished.")
                return
            self._show_traj_point(index)
            self._traj_job = self.root.after(60, step, index + 1)

        step(0)

    def plot_trajectory(self) -> None:
        results = self.traj_results
        if not results:
            messagebox.showinfo("Pull plot", "Run a trajectory first.", parent=self.root)
            return
        pulls = np.array([np.asarray(r.pulls_mm) for r in results])
        tensions = np.array([np.asarray(r.state.tendon_tensions_N) for r in results])
        error = np.array([r.position_error_mm for r in results])
        index = np.arange(len(results))
        window = tk.Toplevel(self.root)
        window.title("Trajectory - tendon pulls, tensions and error")
        figure = Figure(figsize=(7.5, 8.0))
        axes = [figure.add_subplot(5, 1, row + 1) for row in range(5)]
        for section in range(3):
            for tendon in range(self.n):
                angle = self.angles[section][tendon]
                axes[section].plot(index, pulls[:, section, tendon],
                                   color=SEGMENT_COLORS[section],
                                   linestyle=WIRE_LINESTYLES[tendon],
                                   label=f"T{tendon + 1} ({angle:.0f}\N{DEGREE SIGN})")
                axes[3].plot(index, tensions[:, section, tendon],
                             color=SEGMENT_COLORS[section],
                             linestyle=WIRE_LINESTYLES[tendon], linewidth=1.0)
            axes[section].set_ylabel(f"S{section + 1} pull (mm)")
            axes[section].legend(fontsize=7, loc="upper right", ncol=self.n)
        axes[3].set_ylabel("Tension (N)")
        axes[4].semilogy(index, np.maximum(error, 1e-6), "k.-")
        axes[4].set_ylabel("Pos. error (mm)")
        axes[4].set_xlabel("trajectory point")
        for axis in axes:
            axis.grid(alpha=0.3)
        figure.tight_layout()
        FigureCanvasTkAgg(figure, master=window).get_tk_widget().pack(
            fill="both", expand=True)

    def export_trajectory(self) -> None:
        results = self.traj_results
        if not results:
            messagebox.showinfo("Export", "Run a trajectory first.", parent=self.root)
            return
        if self._traj_job is not None:
            messagebox.showinfo("Export", "Wait until the trajectory has finished.",
                                parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Export trajectory",
            initialfile=f"trajectory_{self.traj_shape.get().lower()}.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        header = [f"S{s + 1}T{t + 1}_pull_mm" for s in range(3) for t in range(self.n)]
        header += [f"S{s + 1}T{t + 1}_tension_N" for s in range(3) for t in range(self.n)]
        header += ["target_x_mm", "target_y_mm", "target_z_mm",
                   "tip_x_mm", "tip_y_mm", "tip_z_mm", "error_mm", "reached"]
        try:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                for target, result in zip(self.traj_path, results):
                    writer.writerow(
                        [f"{v:.4f}" for v in np.ravel(result.pulls_mm)]
                        + [f"{v:.4f}" for v in np.ravel(result.state.tendon_tensions_N)]
                        + [f"{v:.4f}" for v in target]
                        + [f"{v:.4f}" for v in result.state.tip_position]
                        + [f"{result.position_error_mm:.5f}",
                           "1" if result.target_reached else "0"])
        except OSError as exc:
            messagebox.showerror("Export", str(exc), parent=self.root)
            return
        self.status.set(f"{len(results)} trajectory points exported to {path}.")

    def clear_trajectory(self) -> None:
        self.stop_trajectory(quiet=True)
        self.traj_path = None
        self.traj_traced, self.traj_results = [], []
        self.traj_summary.set("")
        self._refresh()
        self.status.set("Trajectory cleared.")

    def _draw_hole_layout(self) -> None:
        try:
            _lengths, offset, disk_radius, _disks = self._geometry_values()
        except (ValueError, TypeError):
            return
        if not (math.isfinite(offset) and math.isfinite(disk_radius)
                and 0 < offset < disk_radius):
            return
        self.hole_figure.clear()
        limit = 1.75 * disk_radius
        circle = np.linspace(0.0, 2.0 * np.pi, 100)
        coordinate_lines = ["Hole centers (x, y) in mm, disk frame viewed from the tip "
                            "(+Z toward you):"]
        for section in range(3):
            ax = self.hole_figure.add_subplot(1, 3, section + 1)
            ax.fill(disk_radius * np.cos(circle), disk_radius * np.sin(circle),
                    color=SEGMENT_COLORS[section], alpha=0.12)
            ax.plot(disk_radius * np.cos(circle), disk_radius * np.sin(circle),
                    color=SEGMENT_COLORS[section], linewidth=2.0)
            ax.plot(offset * np.cos(circle), offset * np.sin(circle),
                    color="#999", linewidth=0.8, linestyle="--")
            ax.plot(0, 0, marker="+", color="#222", markersize=10)

            arrow_length = 1.5 * disk_radius
            ax.annotate("", xy=(arrow_length, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=TIP_AXIS_COLORS[0], lw=1.6))
            ax.annotate("", xy=(0, arrow_length), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=TIP_AXIS_COLORS[1], lw=1.6))
            ax.text(arrow_length, -0.12 * disk_radius, "X", color=TIP_AXIS_COLORS[0],
                    fontweight="bold", ha="center", va="top")
            ax.text(-0.12 * disk_radius, arrow_length, "Y", color=TIP_AXIS_COLORS[1],
                    fontweight="bold", ha="right", va="center")
            ax.plot(0, 0, marker="o", markersize=13, markerfacecolor="none",
                    markeredgecolor=TIP_AXIS_COLORS[2], markeredgewidth=1.5)
            ax.plot(0, 0, marker=".", markersize=6, color=TIP_AXIS_COLORS[2])
            ax.text(0.12 * disk_radius, -0.12 * disk_radius, "Z", color=TIP_AXIS_COLORS[2],
                    fontweight="bold", ha="left", va="top")

            hole_count = 0
            for owner in range(section, 3):
                for tendon, angle_deg in enumerate(self.angles[owner]):
                    angle = math.radians(angle_deg)
                    x, y = offset * math.cos(angle), offset * math.sin(angle)
                    ax.plot(x, y, marker="o", markersize=8,
                            markerfacecolor=SEGMENT_COLORS[owner],
                            markeredgecolor="#222", linestyle="none")
                    label_radius = 1.22 * disk_radius
                    ax.text(label_radius * math.cos(angle), label_radius * math.sin(angle),
                            f"S{owner + 1}T{tendon + 1}\n{angle_deg:.0f}\N{DEGREE SIGN}",
                            color=SEGMENT_COLORS[owner], fontsize=7.5,
                            ha="center", va="center")
                    hole_count += 1
            coordinate_lines.append(f"S{section + 1}: " + "   ".join(
                f"T{tendon + 1} {angle_deg:3.0f}\N{DEGREE SIGN} "
                f"({offset * math.cos(math.radians(angle_deg)):6.2f}, "
                f"{offset * math.sin(math.radians(angle_deg)):6.2f})"
                for tendon, angle_deg in enumerate(self.angles[section])))
            position = ("base", "middle", "tip")[section]
            ax.set_title(f"Segment {section + 1} disk ({position})\n{hole_count} holes",
                         color=SEGMENT_COLORS[section], fontsize=10)
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.grid(True, linewidth=0.4, alpha=0.5)
            ax.set_xlabel("x (mm)", fontsize=8)
        self.hole_figure.suptitle(
            f"Disk hole layout: hole radius r = {offset:g} mm, disk radius "
            f"R = {disk_radius:g} mm.  Filled color = segment where the tendon ends.",
            fontsize=10)
        self.hole_figure.tight_layout()
        self.hole_canvas.draw_idle()
        self.hole_text.set("\n".join(coordinate_lines))

    def _pull_values(self) -> list[list[float]]:
        return [[scale.get() for scale in segment] for segment in self.pulls]

    def _geometry_values(self) -> tuple[list[float], float, float, int]:
        return (
            [float(var.get()) for var in self.length_vars],
            float(self.offset.get()),
            float(self.disk_radius.get()),
            int(self.disks_per_segment.get()),
        )

    def _tension_values(self) -> tuple[float, float, float, float]:
        return tuple(float(var.get()) for var in self.tension_vars)

    def _gravity_vector(self) -> tuple[float, float, float]:
        """Gravity (m/s^2, base frame) from the x / y / z fields."""
        try:
            vector = tuple(float(var.get()) for var in self.gravity_vars)
        except ValueError:
            raise ValueError("Gravity must be three numbers (m/s^2).") from None
        if not all(math.isfinite(v) for v in vector):
            raise ValueError("Gravity must be three finite numbers (m/s^2).")
        return vector

    def _gravity_load(self, disks: int) -> GravityLoad | None:
        load = GravityLoad(self._gravity_vector(),
                           float(self.disk_mass.get()), float(self.tip_mass.get()), disks)
        return load if load.active else None

    def _compute_state(self) -> tuple[TendonState, np.ndarray | None]:
        """Forward state, plus the tip sag versus the gravity-free robot."""
        lengths, offset, disk_radius, disks = self._geometry_values()
        tendon_stiffness, bending_stiffness, pretension, minimum_tension = (
            self._tension_values()
        )
        kwargs = dict(
            tendon_stiffness_N_per_mm=tendon_stiffness,
            bending_stiffness_Nmm2=bending_stiffness,
            pretension_N=pretension, minimum_tension_N=minimum_tension,
        )
        gravity = self._gravity_load(disks)
        pulls = self._pull_values()
        state = forward_kinematics(lengths, offset, pulls, disk_radius, disks,
                                   gravity=gravity, **kwargs)
        sag = None
        if gravity is not None:
            free = forward_kinematics(lengths, offset, pulls, disk_radius, disks,
                                      samples_per_segment=2, **kwargs)
            sag = state.tip_position - free.tip_position
        return state, sag

    def apply_geometry(self) -> None:
        try:
            layout_changed = self._apply_layout()
        except ValueError as exc:
            messagebox.showerror("Invalid tendon holes", str(exc), parent=self.root)
            return
        try:
            state, sag = self._compute_state()
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
            messagebox.showerror("Invalid geometry", str(exc), parent=self.root)
            return
        self._draw(state, sag)
        self._draw_hole_layout()
        saved = self._save_settings()
        if layout_changed:
            self._trajectory_defaults()
        note = " Saved to robot_config.json." if saved else ""
        if layout_changed:
            self.status.set(f"Settings applied: {self.n} tendons per segment; "
                            f"pulls reset.{note}")
        else:
            self.status.set(f"Settings applied (geometry, tension, gravity).{note}")

    def _save_settings(self) -> bool:
        """Save the hole layout and the mounting / gravity settings."""
        count, offsets = self._layout_values()
        config = RobotConfig(count, offsets, self.mounting.get(), self._gravity_vector(),
                             float(self.disk_mass.get()), float(self.tip_mass.get()))
        try:
            save_config(config)
        except OSError as exc:
            messagebox.showwarning("robot_config.json",
                                   f"Settings applied but not saved:\n{exc}",
                                   parent=self.root)
            return False
        self.config = config
        return True

    def _set_scale(self, section: int, tendon: int, value: float) -> None:
        scale = self.pulls[section][tendon]
        previous = scale.get()
        scale.set(value)
        if scale.get() != previous:
            self._programmatic[(section, tendon)] = scale.get()

    def _on_pull_change(self, section: int, tendon: int) -> None:
        if tendon >= len(self.pulls[section]):
            return  # a slider from a previous tendon layout
        expected = self._programmatic.pop((section, tendon), None)
        if expected is not None and self.pulls[section][tendon].get() == expected:
            # Set by code (IK, follower, reset, trajectory), which redraws itself.
            return
        if self.control_mode.get() == "follower":
            self._apply_follower(section, tendon)
        self._request_refresh()

    def _request_refresh(self) -> None:
        """Redraw once when Tk is idle; merges the many events of a slider drag."""
        if getattr(self, "_refresh_job", None) is None:
            self._refresh_job = self.root.after_idle(self._run_requested_refresh)

    def _run_requested_refresh(self) -> None:
        self._refresh_job = None
        self._refresh()

    def _apply_follower(self, section: int, tendon: int) -> None:
        try:
            lengths, offset, _disk_radius, disks = self._geometry_values()
            pulls = follower_pulls(
                self._pull_values(), section, tendon, lengths, offset,
                *self._tension_values(), gravity=self._gravity_load(disks),
            )
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
            return
        for other in range(self.n):
            if other != tendon:
                value = min(PULL_LIMIT_MM, max(-PULL_LIMIT_MM,
                                              float(pulls[section, other])))
                self._set_scale(section, other, round(value, 2))

    def reset_pulls(self) -> None:
        for section in range(3):
            for tendon in range(self.n):
                self._set_scale(section, tendon, 0.0)
        self._refresh()

    def jog_pull(self, section: int, tendon: int, direction: int) -> None:
        try:
            step = float(self.pull_step.get())
            if not math.isfinite(step) or step <= 0:
                raise ValueError("Pull step must be a positive finite number.")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        scale = self.pulls[section][tendon]
        value = min(PULL_LIMIT_MM, max(-PULL_LIMIT_MM,
                                      scale.get() + direction * step))
        self._set_scale(section, tendon, round(value, 2))
        if self.control_mode.get() == "follower":
            self._apply_follower(section, tendon)
        self._refresh()

    def _match_direction(self) -> bool:
        return self.ik_target.get() == IK_TARGET_LABELS[1]

    def _toggle_orientation_fields(self) -> None:
        state = "normal" if self._match_direction() else "disabled"
        for entry in self.ik_direction_entries:
            entry.configure(state=state)

    JOG_REPEAT_DELAY_MS = 400
    JOG_REPEAT_INTERVAL_MS = 60

    def _start_jog(self, axis: int, sign: int) -> None:
        """Jog once now, then keep jogging while the button is held."""
        self._stop_jog()
        if not self.jog_tip(axis, sign):
            return
        self._jog_job = self.root.after(self.JOG_REPEAT_DELAY_MS,
                                        self._repeat_jog, axis, sign)

    def _repeat_jog(self, axis: int, sign: int) -> None:
        self._jog_job = None
        if not self.jog_tip(axis, sign):
            return
        # The interval starts after the solve, so slow IK modes do not pile up.
        self._jog_job = self.root.after(self.JOG_REPEAT_INTERVAL_MS,
                                        self._repeat_jog, axis, sign)

    def _stop_jog(self) -> None:
        if self._jog_job is not None:
            self.root.after_cancel(self._jog_job)
            self._jog_job = None

    def jog_tip(self, axis: int, sign: int) -> bool:
        """Offset the IK target from the current tip along a base axis and solve.

        Returns True when the target was reached (jogging may continue). When
        it was not, a held jog stops and the unreachable box is shown.
        """
        try:
            step = float(self.jog_step.get())
            if not math.isfinite(step) or step <= 0:
                raise ValueError("Jog step must be a positive finite number.")
            state, _sag = self._compute_state()
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
            self._stop_jog()
            self.ik_status.set(str(exc))
            return False
        target = np.array(state.tip_position, dtype=float)
        target[axis] += sign * step
        for var, value in zip(self.ik_position_vars, target):
            var.set(f"{value:.2f}")
        result = self.solve_ik(warn_unreachable=False)
        if result is None:
            self._stop_jog()
            return False
        if not result.target_reached:
            # Stop repeating before the modal box takes the mouse release.
            self._stop_jog()
            self._show_unreachable(result, target)
            return False
        moved = float(result.state.tip_position[axis] - state.tip_position[axis]) * sign
        if moved < 0.5 * step:
            # Within tolerance but the tip barely moves: the workspace edge.
            self._stop_jog()
            name = "XYZ"[axis]
            messagebox.showwarning(
                "Cannot move further",
                f"The tip cannot move further along {'+' if sign > 0 else '-'}{name}: "
                f"it moved {moved:.2f} mm of the {step:g} mm step.\n\n"
                "It is at the edge of the workspace in this direction.",
                parent=self.root)
            return False
        return True

    def solve_ik(self, warn_unreachable: bool = True):
        """Solve IK for the Inverse-tab target; return the result or None."""
        self.ik_status.set("Solving...")
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        previous_pulls = self._pull_values()
        try:
            target_position = [float(var.get()) for var in self.ik_position_vars]
            lengths, offset, disk_radius, disks = self._geometry_values()
            tendon_stiffness, bending_stiffness, pretension, minimum_tension = (
                self._tension_values()
            )
            direction = None
            if self._match_direction():
                theta_deg, phi_deg = (float(var.get()) for var in self.ik_direction_vars)
                if not 0.0 <= theta_deg <= 180.0:
                    raise ValueError("Theta must be between 0 and 180 degrees.")
                theta, phi = math.radians(theta_deg), math.radians(phi_deg)
                direction = (
                    math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi),
                    math.cos(theta),
                )
            result = inverse_kinematics(
                lengths, offset, target_position, direction, previous_pulls,
                disk_radius, disks,
                match_direction=self._match_direction(),
                tendon_stiffness_N_per_mm=tendon_stiffness,
                bending_stiffness_Nmm2=bending_stiffness,
                pretension_N=pretension, minimum_tension_N=minimum_tension,
                mode=IK_MODE_LABELS[self.ik_mode.get()],
                gravity=self._gravity_load(disks),
            )
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
            self.ik_status.set("IK not solved.")
            messagebox.showerror("Invalid IK target", str(exc), parent=self.root)
            return None
        finally:
            self.root.configure(cursor="")

        self._setting_ik = True
        try:
            for section, values in enumerate(result.pulls_mm):
                for tendon, value in enumerate(values):
                    self._set_scale(section, tendon, float(value))
        finally:
            self._setting_ik = False
        self._refresh()

        if result.target_reached:
            label = "Target reached"
        elif result.optimizer_success:
            label = "Closest bounded solution; target not fully reached"
        else:
            label = "Solver stopped before convergence"
        errors = f"Position error {result.position_error_mm:.2f} mm"
        if result.direction_error_deg is not None:
            errors += f", direction error {result.direction_error_deg:.2f} deg"
        self.ik_status.set(f"[{result.mode}] {label}. {errors}.")
        final = np.asarray(self._pull_values())
        delta = final - np.asarray(previous_pulls)
        lines = ["Tendon motor pulls (mm)   final   (\u0394 move)"]
        for section in range(3):
            for tendon in range(self.n):
                angle = self.angles[section][tendon]
                lines.append(
                    f"S{section + 1} T{tendon + 1} ({angle:3.0f}\N{DEGREE SIGN})"
                    f"        {final[section, tendon]:+7.2f}  ({delta[section, tendon]:+7.2f})"
                )
        lines.append("+ = pull in (shorten), - = pay out")
        self.ik_pulls_text.set("\n".join(lines))
        if warn_unreachable and not result.target_reached:
            self._show_unreachable(result, target_position)
        return result

    def _show_unreachable(self, result, target_position) -> None:
        """Explain in a message box that IK could not reach the target."""
        tip = result.state.tip_position
        lines = [
            "The target cannot be reached within the tolerance.",
            "",
            "Target XYZ (mm):       " + "  ".join(f"{v:8.2f}" for v in target_position),
            "Closest tip XYZ (mm):  " + "  ".join(f"{v:8.2f}" for v in tip),
            f"Position error: {result.position_error_mm:.2f} mm "
            f"(limit {REACH_POSITION_TOL_MM:g} mm)",
        ]
        direction_bad = (result.direction_error_deg is not None
                         and result.direction_error_deg > REACH_DIRECTION_TOL_DEG)
        if result.direction_error_deg is not None:
            lines.append(f"Direction error: {result.direction_error_deg:.2f} deg "
                         f"(limit {REACH_DIRECTION_TOL_DEG:g} deg)")
        reasons = []
        try:
            total_length = sum(self._geometry_values()[0])
        except (ValueError, TypeError):
            total_length = None
        if (total_length is not None
                and float(np.linalg.norm(target_position)) > total_length):
            reasons.append(f"The target is {np.linalg.norm(target_position):.1f} mm from "
                           f"the base, farther than the robot length "
                           f"({total_length:g} mm).")
        if np.any(np.abs(result.pulls_mm) >= PULL_LIMIT_MM - 0.01):
            reasons.append(f"Some pulls are at the \u00b1{PULL_LIMIT_MM:g} mm limit: the "
                           "target is probably outside the workspace.")
        if result.mode == "follower":
            reasons.append("Follower mode reaches fewer poses; try Position or "
                           "Tension mode.")
        if direction_bad:
            reasons.append("The position alone may be reachable; try Target = "
                           "Position only, or another direction.")
        if not result.optimizer_success:
            reasons.append("The solver stopped before converging; click Solve IK "
                           "again to continue from here.")
        if not reasons:
            reasons.append("The target is probably outside the workspace (bending "
                           "shortens the robot, so points near full length are "
                           "hard to reach); try a closer target.")
        lines += ["", "Possible causes:"] + [f"- {reason}" for reason in reasons]
        lines += ["", "The sliders show the closest solution found."]
        messagebox.showwarning("Target unreachable", "\n".join(lines), parent=self.root)

    def _refresh(self, _value: str | None = None) -> None:
        if self._setting_ik:
            return
        try:
            state, sag = self._compute_state()
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
            self.status.set("Geometry is invalid; correct it and click Apply all settings.")
            return
        self._draw(state, sag)
        self.status.set("Forward simulation updated.")

    def _on_scroll(self, event) -> None:
        self._zoom(0.8 if event.button == "up" else 1.25)

    def _zoom(self, factor: float) -> None:
        if self._view_limits is None:
            return
        self._view_angles = (self.ax.elev, self.ax.azim)
        zoomed = []
        for lower, upper in self._view_limits:
            center = (lower + upper) / 2.0
            half_range = max((upper - lower) * factor / 2.0, 1.0)
            zoomed.append((center - half_range, center + half_range))
        self._view_limits = tuple(zoomed)
        self._apply_view()
        self.canvas.draw_idle()

    def reset_view(self) -> None:
        if self._default_view_limits is None:
            return
        self._view_limits = self._default_view_limits
        self._view_angles = (22.0, -55.0)
        self._apply_view()
        self.canvas.draw_idle()

    def _apply_view(self) -> None:
        if self._view_limits is None:
            return
        self.ax.set_xlim(*self._view_limits[0])
        self.ax.set_ylim(*self._view_limits[1])
        self.ax.set_zlim(*self._view_limits[2])
        self.ax.set_box_aspect((1, 1, 1))
        self.ax.view_init(elev=self._view_angles[0], azim=self._view_angles[1])

    def _draw(self, state: TendonState, sag: np.ndarray | None = None) -> None:
        if self._view_limits is None:
            lengths, _, disk_radius, _ = self._geometry_values()
            total_length = sum(lengths)
            extent = max(total_length * 0.75 + disk_radius, 30.0)
            center_z = total_length / 2.0
            self._view_limits = (
                (-extent, extent),
                (-extent, extent),
                (center_z - extent, center_z + extent),
            )
            self._default_view_limits = self._view_limits
        else:
            self._view_angles = (self.ax.elev, self.ax.azim)
        self.ax.clear()
        points = state.backbone_points
        for section, segment_points in enumerate(state.segment_points):
            color = SEGMENT_COLORS[section]
            self.ax.plot(segment_points[:, 0], segment_points[:, 1], segment_points[:, 2],
                         color=color, linewidth=3.0, label=f"Segment {section + 1}")

        for section, rings in enumerate(state.disk_rings):
            # One line per segment, rings separated by NaN rows: far fewer
            # artists to build and render than one line per ring.
            gap = np.full((rings.shape[0], 1, 3), np.nan)
            joined = np.concatenate((rings, gap), axis=1).reshape(-1, 3)
            self.ax.plot(joined[:, 0], joined[:, 1], joined[:, 2],
                         color=SEGMENT_COLORS[section], linewidth=1.5, alpha=0.75)

        for section, (holes, paths) in enumerate(zip(state.hole_centers,
                                                     state.tendon_paths)):
            for tendon in range(self.n):
                path = paths[tendon]
                self.ax.plot(path[:, 0], path[:, 1], path[:, 2],
                             color=SEGMENT_COLORS[section], linewidth=1.8,
                             linestyle=WIRE_LINESTYLES[tendon])
            self.ax.scatter(
                holes[:, :, 0].ravel(), holes[:, :, 1].ravel(), holes[:, :, 2].ravel(),
                s=10, marker="o", facecolors="white", edgecolors="#222",
                linewidths=0.7, depthshade=False,
            )

        tip = state.tip_position
        disk_radius = float(np.max(np.linalg.norm(
            state.disk_rings[0][0] - points[0], axis=1)))
        base_half = 2.0 * disk_radius
        base_x, base_y = np.meshgrid((-base_half, base_half), (-base_half, base_half))
        self.ax.plot_surface(base_x, base_y, np.zeros_like(base_x), color="#9e9e9e",
                             alpha=0.55, edgecolor="#424242", linewidth=1.0)
        self.ax.plot([], [], marker="s", linestyle="none", color="#9e9e9e",
                     markeredgecolor="#424242", markersize=9, label="Base")
        self.ax.scatter(*tip, color="#e53935", s=42, label="Tip")
        arc_length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
        axis_length = max(0.2 * arc_length, 10.0)
        for axis, (name, color) in enumerate(zip("XYZ", TIP_AXIS_COLORS)):
            end = tip + axis_length * state.tip_rotation[:, axis]
            self.ax.plot(*zip(tip, end), color=color, linewidth=2.2)
            self.ax.text(*end, name, color=color, fontsize=9, fontweight="bold")
        try:
            gravity = np.asarray(self._gravity_vector())
        except ValueError:
            gravity = np.zeros(3)
        if sag is not None and np.any(gravity):
            arrow = 0.25 * arc_length * gravity / np.linalg.norm(gravity)
            middle = np.array((-1.4 * base_half, -1.4 * base_half, 0.0))
            start = middle - arrow / 2.0
            self.ax.quiver(*start, *arrow, color=GRAVITY_COLOR, linewidth=2.5,
                           arrow_length_ratio=0.3)
            self.ax.text(*(start + arrow), " g", color=GRAVITY_COLOR, fontsize=10,
                         fontweight="bold")
            self.ax.plot([], [], color=GRAVITY_COLOR, linewidth=2.5, label="Gravity")
        path = getattr(self, "traj_path", None)
        if path is not None:
            self.ax.plot(path[:, 0], path[:, 1], path[:, 2], color=TRAJECTORY_COLOR,
                         linestyle="--", linewidth=1.2, label="Trajectory")
        if getattr(self, "traj_traced", None):
            traced = np.array(self.traj_traced)
            self.ax.plot(traced[:, 0], traced[:, 1], traced[:, 2], color="#e53935",
                         linewidth=1.6, label="Tip trace")
        self.ax.set_xlabel("X (mm)")
        self.ax.set_ylabel("Y (mm)")
        self.ax.set_zlabel("Z (mm)")
        self.ax.set_title(f"continum robot (3 segments, {3 * self.n} coupled tendons)")
        self.ax.legend(loc="upper left", fontsize=8)
        self._apply_view()
        self.canvas.draw_idle()

        bend_lines = [
            f"S{i + 1}: {math.degrees(angle):5.1f}\N{DEGREE SIGN} / "
            f"{round(math.degrees(direction), 1) + 0.0:6.1f}\N{DEGREE SIGN}"
            for i, (angle, direction) in enumerate(
                zip(state.bend_angles, state.bend_directions))
        ]
        tension_lines = [
            f"S{i + 1} tension: " + " / ".join(f"{value:.2f}" for value in tensions) + " N"
            for i, tensions in enumerate(state.tendon_tensions_N)
        ]
        gravity_line = "Gravity: off"
        if sag is not None:
            mounting = self.mounting.get()
            if mounting == "Custom":
                mounting = "Custom (" + ", ".join(
                    f"{v:g}" for v in self._gravity_vector()) + ") m/s^2"
            gravity_line = (f"Gravity: {mounting};  tip sag vs. no gravity "
                            f"{np.linalg.norm(sag):.2f} mm  (dx={sag[0]:+.2f} "
                            f"dy={sag[1]:+.2f} dz={sag[2]:+.2f})")
        rotation = state.tip_rotation
        theta = math.degrees(math.acos(max(-1.0, min(1.0, rotation[2, 2]))))
        phi = (math.degrees(math.atan2(rotation[1, 2], rotation[0, 2]))
               if theta > 1e-6 else 0.0)
        self.pose_text.set(
            f"Tip (world)  X {tip[0]:8.2f}   Y {tip[1]:8.2f}   Z {tip[2]:8.2f}  mm\n"
            f"Tip z-axis   theta {theta:7.2f}\N{DEGREE SIGN}   phi {phi + 0.0:7.2f}\N{DEGREE SIGN}"
        )
        self.readout.set(
            f"Segment bend angle / direction:  {'   '.join(bend_lines)}\n"
            + "\n".join(tension_lines) + "\n" + gravity_line
            + "\ntheta from world +Z, phi azimuth from world +X"
        )


def main() -> None:
    root = tk.Tk()
    try:
        config = load_and_apply()
    except ValueError as exc:
        root.withdraw()
        messagebox.showerror("robot_config.json",
                             f"{exc}\n\nFix {CONFIG_FILE} and start again.")
        root.destroy()
        return
    TendonSimulator(root, config)
    root.mainloop()


if __name__ == "__main__":
    main()
