"""The plot area (right side): 3D view of the robot and the disk-hole layout."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core import tendon_model
from core.tendon_model import TendonState, forward_kinematics
from gui.common import (
    GRAVITY_COLOR, SEGMENT_COLORS, TIP_AXIS_COLORS, TRAJECTORY_COLOR, WIRE_LINESTYLES,
    direction_angles,
)

DEFAULT_VIEW_ANGLES = (22.0, -55.0)


class PlotView:
    def _build_plot(self, parent):
        self.plot_tabs = ttk.Notebook(parent)
        self.plot_tabs.pack(fill="both", expand=True)
        plot_panel = ttk.Frame(self.plot_tabs, padding=(0, 4, 0, 0))
        holes_panel = ttk.Frame(self.plot_tabs, padding=(0, 4, 0, 0))
        self.plot_tabs.add(plot_panel, text="3D view")
        self.plot_tabs.add(holes_panel, text="Disk holes")
        self.plot_tabs.bind("<<NotebookTabChanged>>", lambda _e: self._draw_hole_layout())

        self.hole_text = tk.StringVar()
        ttk.Label(holes_panel, textvariable=self.hole_text, font=("Consolas", 9),
                  justify="left").pack(side="bottom", anchor="w", pady=(4, 0))
        self.hole_figure = Figure(figsize=(9, 4), dpi=100)
        self.hole_canvas = FigureCanvasTkAgg(self.hole_figure, master=holes_panel)
        self.hole_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        self.figure = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.figure.add_subplot(projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_panel)
        self._view_limits = None
        self._default_view_limits = None
        self._view_angles = DEFAULT_VIEW_ANGLES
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
                 anchor="w", padx=8, pady=4, relief="groove").pack(side="top", fill="x",
                                                                    pady=(0, 4))
        controls = ttk.Frame(plot_panel)
        controls.pack(side="bottom", anchor="w", pady=(2, 2))
        ttk.Button(controls, text="Zoom +", width=9,
                   command=lambda: self._zoom(0.8)).pack(side="left", padx=2)
        ttk.Button(controls, text="Zoom -", width=9,
                   command=lambda: self._zoom(1.25)).pack(side="left", padx=2)
        ttk.Button(controls, text="Reset view", width=10,
                   command=self.reset_view).pack(side="left", padx=2)
        ttk.Label(controls, text="Scroll to zoom; drag to rotate",
                  foreground="#555").pack(side="left", padx=6)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    # ------------------------------------------------------------ model
    def _compute_state(self) -> tuple[TendonState, np.ndarray | None]:
        """Forward state of the sliders with the applied settings, plus the tip sag
        compared with the same robot without gravity (None without gravity)."""
        c = self.config
        kwargs = c.model_kwargs()
        gravity = kwargs.pop("gravity")
        pulls = self._pull_values()
        state = forward_kinematics(c.segment_lengths_mm, c.tendon_offset_mm, pulls,
                                   gravity=gravity, **kwargs)
        sag = None
        if gravity is not None:
            free = forward_kinematics(c.segment_lengths_mm, c.tendon_offset_mm, pulls,
                                      samples_per_segment=2, **kwargs)
            sag = state.tip_position - free.tip_position
        return state, sag

    def refresh(self):
        """Recompute the robot from the sliders and redraw."""
        if self._setting_ik:
            return
        try:
            state, sag = self._compute_state()
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.status.set(f"Cannot compute the robot: {exc}")
            return
        self._draw(state, sag)

    def _update_layout_texts(self):
        n, total = self.n, 3 * self.n
        self.root.title(f"Continuum robot simulator - 3 segments, {total} coupled tendons")
        self.subtitle_text.set(f"3 segments · {3 * n} / {2 * n} / {n}-hole disks · "
                               f"{total} coupled tendons")
        self.inverse_help_text.set(
            f"Position: all {total} motor positions are free.\n"
            "Tension: any bend direction; only the tendons needed\n"
            "rise above T0, the others stay at pretension T0.\n"
            "Follower: one driven tendon per segment, the others\n"
            "hold T0 (fewer reachable poses than Tension mode).\n"
            "theta is measured from +Z; phi is the azimuth from +X.\n"
            "Jog: hold a button to keep moving (one IK solve per step).")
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
            "Gravity and hole count: see the Config tab.\n"
            "Friction and other external loads are not modeled.")
        self.traj_note_text.set(
            "Each point is solved from the previous solution, so the\n"
            "pulls change smoothly. The run starts from the current\n"
            "pulls. Geometry, tension and gravity come from the\n"
            f"Config tab. Export CSV lists the {total} motor pulls\n"
            "per point.")

    # ------------------------------------------------------------ 3D view
    def _on_scroll(self, event):
        self._zoom(0.8 if event.button == "up" else 1.25)

    def _zoom(self, factor: float):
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

    def reset_view(self):
        if self._default_view_limits is None:
            return
        self._view_limits = self._default_view_limits
        self._view_angles = DEFAULT_VIEW_ANGLES
        self._apply_view()
        self.canvas.draw_idle()

    def _apply_view(self):
        if self._view_limits is None:
            return
        self.ax.set_xlim(*self._view_limits[0])
        self.ax.set_ylim(*self._view_limits[1])
        self.ax.set_zlim(*self._view_limits[2])
        self.ax.set_box_aspect((1, 1, 1))
        self.ax.view_init(elev=self._view_angles[0], azim=self._view_angles[1])

    def _draw(self, state: TendonState, sag: np.ndarray | None = None):
        c = self.config
        if self._view_limits is None:
            total_length = sum(c.segment_lengths_mm)
            extent = max(total_length * 0.75 + c.disk_radius_mm, 30.0)
            center_z = total_length / 2.0
            self._view_limits = ((-extent, extent), (-extent, extent),
                                 (center_z - extent, center_z + extent))
            self._default_view_limits = self._view_limits
        else:
            self._view_angles = (self.ax.elev, self.ax.azim)
        ax = self.ax
        ax.clear()
        points = state.backbone_points
        for section, segment_points in enumerate(state.segment_points):
            ax.plot(segment_points[:, 0], segment_points[:, 1], segment_points[:, 2],
                    color=SEGMENT_COLORS[section], linewidth=3.0, label=f"Segment {section + 1}")
        for section, rings in enumerate(state.disk_rings):
            # One line per segment, rings separated by NaN rows: far fewer
            # artists to build and render than one line per ring.
            gap = np.full((rings.shape[0], 1, 3), np.nan)
            joined = np.concatenate((rings, gap), axis=1).reshape(-1, 3)
            ax.plot(joined[:, 0], joined[:, 1], joined[:, 2],
                    color=SEGMENT_COLORS[section], linewidth=1.5, alpha=0.75)
        for section, (holes, paths) in enumerate(zip(state.hole_centers, state.tendon_paths)):
            for tendon in range(self.n):
                path = paths[tendon]
                ax.plot(path[:, 0], path[:, 1], path[:, 2], color=SEGMENT_COLORS[section],
                        linewidth=1.8, linestyle=WIRE_LINESTYLES[tendon])
            ax.scatter(holes[:, :, 0].ravel(), holes[:, :, 1].ravel(), holes[:, :, 2].ravel(),
                       s=10, marker="o", facecolors="white", edgecolors="#222",
                       linewidths=0.7, depthshade=False)

        tip = state.tip_position
        base_half = 2.0 * c.disk_radius_mm
        base_x, base_y = np.meshgrid((-base_half, base_half), (-base_half, base_half))
        ax.plot_surface(base_x, base_y, np.zeros_like(base_x), color="#9e9e9e",
                        alpha=0.55, edgecolor="#424242", linewidth=1.0)
        ax.plot([], [], marker="s", linestyle="none", color="#9e9e9e",
                markeredgecolor="#424242", markersize=9, label="Base")
        ax.scatter(*tip, color="#e53935", s=42, label="Tip")
        arc_length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
        axis_length = max(0.2 * arc_length, 10.0)
        for axis, (name, color) in enumerate(zip("XYZ", TIP_AXIS_COLORS)):
            end = tip + axis_length * state.tip_rotation[:, axis]
            ax.plot(*zip(tip, end), color=color, linewidth=2.2)
            ax.text(*end, name, color=color, fontsize=9, fontweight="bold")
        gravity = np.asarray(c.gravity_mps2)
        if sag is not None and np.any(gravity):
            arrow = 0.25 * arc_length * gravity / np.linalg.norm(gravity)
            middle = np.array((-1.4 * base_half, -1.4 * base_half, 0.0))
            start = middle - arrow / 2.0
            ax.quiver(*start, *arrow, color=GRAVITY_COLOR, linewidth=2.5,
                      arrow_length_ratio=0.3)
            ax.text(*(start + arrow), " g", color=GRAVITY_COLOR, fontsize=10,
                    fontweight="bold")
            ax.plot([], [], color=GRAVITY_COLOR, linewidth=2.5, label="Gravity")
        if self.traj_path is not None:
            path = self.traj_path
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color=TRAJECTORY_COLOR,
                    linestyle="--", linewidth=1.2, label="Trajectory")
        if self.traj_traced:
            traced = np.array(self.traj_traced)
            ax.plot(traced[:, 0], traced[:, 1], traced[:, 2], color="#e53935",
                    linewidth=1.6, label="Tip trace")
        self._draw_workspace(ax)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.set_title(f"Continuum robot (3 segments, {3 * self.n} coupled tendons)")
        ax.legend(loc="upper left", fontsize=8)
        self._apply_view()
        self.canvas.draw_idle()

        segment_lines = [
            f"S{i + 1}: bend {math.degrees(angle):5.1f}\N{DEGREE SIGN} toward "
            f"{round(math.degrees(direction), 1) + 0.0:6.1f}\N{DEGREE SIGN}   tension "
            + " / ".join(f"{value:.2f}" for value in tensions) + " N"
            for i, (angle, direction, tensions) in enumerate(zip(
                state.bend_angles, state.bend_directions, state.tendon_tensions_N))
        ]
        gravity_line = "Gravity: off"
        if sag is not None:
            mounting = c.gravity_preset
            if mounting == "Custom":
                mounting = "Custom (" + ", ".join(f"{v:g}" for v in c.gravity_mps2) + ") m/s^2"
            gravity_line = (f"Gravity: {mounting};  tip sag vs. no gravity "
                            f"{np.linalg.norm(sag):.2f} mm  (dx={sag[0]:+.2f} "
                            f"dy={sag[1]:+.2f} dz={sag[2]:+.2f})")
        theta, phi = direction_angles(state.tip_direction)
        self.pose_text.set(
            f"Tip (world)  X {tip[0]:8.2f}   Y {tip[1]:8.2f}   Z {tip[2]:8.2f}  mm\n"
            f"Tip z-axis   theta {theta:7.2f}\N{DEGREE SIGN}   phi {phi:7.2f}\N{DEGREE SIGN}")
        self.readout.set(
            "\n".join(segment_lines) + "\n" + gravity_line
            + "\ntheta from world +Z, phi azimuth from world +X")

    # ------------------------------------------------------------ disk holes
    def _draw_hole_layout(self):
        c = self.config
        offset, disk_radius = c.tendon_offset_mm, c.disk_radius_mm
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
                    ax.plot(x, y, marker="o", markersize=8, markerfacecolor=SEGMENT_COLORS[owner],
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
