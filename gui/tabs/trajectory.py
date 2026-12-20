"""Trajectory tab: line / square / circle / helix tip paths solved point by point."""
from __future__ import annotations

import csv
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core.solver_process import Stopped
from gui.common import (
    IK_MODE_LABELS, SEGMENT_COLORS, TRAJECTORY_SHAPES, WIRE_LINESTYLES, direction_angles,
    direction_vector, entry_row, floats,
)

# The trajectory at start: a circle in a plane normal to +Z (reachable by the
# example robot in every IK mode)
DEFAULT_CIRCLE_CENTER_MM = (0.0, 0.0, 180.0)
DEFAULT_CIRCLE_RADIUS_MM = 100.0


class TrajectoryTab:
    def _build_trajectory_tab(self):
        tab = self._tab("Trajectory")
        self.traj_path: np.ndarray | None = None
        self.traj_traced: list[np.ndarray] = []
        self.traj_results: list = []
        self.traj_start_pulls: np.ndarray | None = None
        self.traj_direction_used = None
        self.traj_mode_used = ""
        self.traj_time = 0.0

        box = ttk.LabelFrame(tab, text=" Path ", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        ttk.Label(box, text="Shape").grid(row=0, column=0, sticky="w")
        self.traj_shape = tk.StringVar(value=TRAJECTORY_SHAPES[2])
        shape_box = ttk.Combobox(box, textvariable=self.traj_shape, state="readonly",
                                 values=TRAJECTORY_SHAPES, width=10)
        shape_box.grid(row=0, column=1, sticky="w", padx=2)
        shape_box.bind("<<ComboboxSelected>>", lambda _e: self._toggle_traj_shape())

        self.traj_frames: dict[str, ttk.Frame] = {}
        for name in TRAJECTORY_SHAPES:
            frame = ttk.Frame(box)
            frame.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
            self.traj_frames[name] = frame
        tilt_note = "Tilt 0 = shape in a plane normal to +Z"
        frame = self.traj_frames["Line"]
        self.traj_line_start = entry_row(frame, 0, "Start x y z (mm)", (0, 0, 0))
        self.traj_line_end = entry_row(frame, 1, "End x y z (mm)", (0, 0, 0))
        self.traj_line_back = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Go and come back",
                        variable=self.traj_line_back).grid(row=2, column=0, sticky="w")
        frame = self.traj_frames["Square"]
        self.traj_square_center = entry_row(frame, 0, "Center x y z (mm)", (0, 0, 0))
        self.traj_square_side = entry_row(frame, 1, "Side length (mm)", (30,))
        self.traj_square_tilt = entry_row(frame, 2, "Tilt about x (deg)", (0,))
        ttk.Label(frame, text=tilt_note, foreground="#555").grid(
            row=3, column=0, columnspan=4, sticky="w")
        frame = self.traj_frames["Circle"]
        self.traj_circle_center = entry_row(frame, 0, "Center x y z (mm)", (0, 0, 0))
        self.traj_circle_radius = entry_row(frame, 1, "Radius (mm)", (15,))
        self.traj_circle_tilt = entry_row(frame, 2, "Tilt about x (deg)", (0,))
        ttk.Label(frame, text=tilt_note, foreground="#555").grid(
            row=3, column=0, columnspan=4, sticky="w")
        frame = self.traj_frames["Helix"]
        self.traj_helix_center = entry_row(frame, 0, "Bottom center x y z", (0, 0, 0))
        self.traj_helix_radius = entry_row(frame, 1, "Radius (mm)", (12,))
        self.traj_helix_pitch = entry_row(frame, 2, "Pitch (mm / turn)", (8,))
        self.traj_helix_turns = entry_row(frame, 3, "Turns", (2,))
        self.traj_helix_tilt = entry_row(frame, 4, "Axis tilt about x (deg)", (0,))
        self.traj_points = entry_row(box, 2, "Number of points", (40,))
        path_buttons = ttk.Frame(box)
        path_buttons.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))
        for column, (text, command) in enumerate((("Preview path", self.preview_trajectory),
                                                  ("Use current tip", self._trajectory_defaults))):
            button = ttk.Button(path_buttons, text=text, command=command)
            button.grid(row=0, column=column, padx=2)
            self._action_buttons.append((button, "run"))

        box = ttk.LabelFrame(tab, text=" Options ", padding=8)
        box.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(box, text="IK mode").grid(row=0, column=0, sticky="w", pady=2)
        self.traj_mode = tk.StringVar(value=next(iter(IK_MODE_LABELS)))
        ttk.Combobox(box, textvariable=self.traj_mode, values=list(IK_MODE_LABELS),
                     state="readonly", width=30).grid(row=0, column=1, columnspan=3,
                                                      sticky="w", padx=(6, 0))
        self.traj_use_direction = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Keep tip direction constant",
                        variable=self.traj_use_direction,
                        command=self._toggle_traj_direction).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.traj_direction = entry_row(box, 2, "   theta, phi (deg)", (0, 0))
        self._traj_direction_entries = [w for w in box.grid_slaves(row=2)
                                        if isinstance(w, ttk.Entry)]

        self._actions(tab, 2, [("▶ Run", self.run_trajectory), ("■ Stop", None),
                               ("Replay", self.replay_trajectory),
                               ("Pull plot", self.plot_trajectory),
                               ("Export CSV...", self.export_trajectory),
                               ("Clear", self.clear_trajectory)])
        self.traj_summary = self._result(tab, 3)
        self.traj_note_text = tk.StringVar()
        ttk.Label(tab, textvariable=self.traj_note_text, foreground="#555",
                  justify="left").grid(row=4, column=0, sticky="w", pady=(8, 0))
        self._toggle_traj_shape()
        self._toggle_traj_direction()

    def _toggle_traj_shape(self):
        for name, frame in self.traj_frames.items():
            if name == self.traj_shape.get():
                frame.grid()
            else:
                frame.grid_remove()

    def _toggle_traj_direction(self):
        state = "normal" if self.traj_use_direction.get() else "disabled"
        for entry in self._traj_direction_entries:
            entry.configure(state=state)

    def _trajectory_initial(self):
        """The fields at start (and after a tendon-layout change): the default circle;
        the other shapes centered on the current tip."""
        self._trajectory_defaults()
        self.traj_shape.set("Circle")
        for var, value in zip(self.traj_circle_center, DEFAULT_CIRCLE_CENTER_MM):
            var.set(f"{value:g}")
        self.traj_circle_radius[0].set(f"{DEFAULT_CIRCLE_RADIUS_MM:g}")
        self.traj_circle_tilt[0].set("0")
        self._toggle_traj_shape()

    def _trajectory_defaults(self):
        """Use current tip: center the trajectory fields on the current tip pose."""
        try:
            state, _sag = self._compute_state()
        except (ValueError, np.linalg.LinAlgError):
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
        put(self.traj_direction, direction_angles(state.tip_direction))

    def _make_trajectory(self) -> np.ndarray:
        def tilted(local, tilt_vars):
            angle = math.radians(floats(tilt_vars, "Tilt")[0])
            rotation = np.array(((1.0, 0.0, 0.0),
                                 (0.0, math.cos(angle), -math.sin(angle)),
                                 (0.0, math.sin(angle), math.cos(angle))))
            return local @ rotation.T

        count = int(floats(self.traj_points, "Number of points")[0])
        if count < 2:
            raise ValueError("Number of points must be at least 2.")
        shape = self.traj_shape.get()
        if shape == "Circle":
            radius = floats(self.traj_circle_radius, "Radius")[0]
            t = np.linspace(0.0, 2.0 * np.pi, count)
            local = np.column_stack((radius * np.cos(t), radius * np.sin(t), np.zeros(count)))
            return (np.array(floats(self.traj_circle_center, "Center"))
                    + tilted(local, self.traj_circle_tilt))
        if shape == "Square":
            half = 0.5 * floats(self.traj_square_side, "Side length")[0]
            corners = np.array(((-half, -half), (half, -half), (half, half),
                                (-half, half), (-half, -half)))
            u = np.linspace(0.0, 4.0, count)
            side = np.minimum(u.astype(int), 3)
            xy = corners[side] + (u - side)[:, None] * (corners[side + 1] - corners[side])
            local = np.column_stack((xy, np.zeros(count)))
            return (np.array(floats(self.traj_square_center, "Center"))
                    + tilted(local, self.traj_square_tilt))
        if shape == "Helix":
            radius = floats(self.traj_helix_radius, "Radius")[0]
            pitch = floats(self.traj_helix_pitch, "Pitch")[0]
            turns = floats(self.traj_helix_turns, "Turns")[0]
            t = np.linspace(0.0, 2.0 * np.pi * turns, count)
            local = np.column_stack((radius * np.cos(t), radius * np.sin(t),
                                     pitch * t / (2.0 * np.pi)))
            return (np.array(floats(self.traj_helix_center, "Center"))
                    + tilted(local, self.traj_helix_tilt))
        start = np.array(floats(self.traj_line_start, "Start"))
        end = np.array(floats(self.traj_line_end, "End"))
        if self.traj_line_back.get():
            s = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * np.pi, count))
        else:
            s = np.linspace(0.0, 1.0, count)
        return start + s[:, None] * (end - start)

    def preview_trajectory(self):
        try:
            self.traj_path = self._make_trajectory()
        except ValueError as exc:
            messagebox.showerror("Trajectory", str(exc), parent=self.root)
            return
        self.traj_traced = []
        self.refresh()
        self.status.set(f"Trajectory preview: {len(self.traj_path)} points.")

    # ------------------------------------------------------------ run
    def run_trajectory(self):
        """▶ Run: solve the points one after the other (background task)."""
        if self.busy():
            return
        try:
            path = self._make_trajectory()
            direction = (direction_vector(*floats(self.traj_direction, "theta, phi"))
                         if self.traj_use_direction.get() else None)
        except ValueError as exc:
            messagebox.showerror("Trajectory", str(exc), parent=self.root)
            return
        c = self.config
        mode_label = self.traj_mode.get()
        mode = IK_MODE_LABELS[mode_label]
        start_pulls = self._pull_values()
        kwargs = dict(match_direction=direction is not None, mode=mode, **c.ik_kwargs())
        output: list = []

        def work(task):
            pulls = start_pulls
            for k, target in enumerate(path):
                if task.stopped:
                    break
                try:
                    result = self.solver.solve(c.segment_lengths_mm, c.tendon_offset_mm,
                                               target, direction, pulls,
                                               should_stop=task.stop.is_set, **kwargs)
                except Stopped:
                    break
                output.append(result)
                pulls = result.pulls_mm
                reached = sum(r.target_reached for r in output)
                task.report(f"point {k + 1}/{len(path)}, error "
                            f"{result.position_error_mm:.3f} mm, reached {reached}/{k + 1}")
            return output

        def progress(task):
            new = output[len(self.traj_results):]
            if new:
                self.traj_results.extend(new)
                self._show_traj_point(len(self.traj_results) - 1)

        def done(task, result, error):
            progress(task)
            self.traj_time = task.elapsed
            self._trajectory_summary()

        self.traj_path = path
        self.traj_traced, self.traj_results = [], []
        self.traj_direction_used = direction
        self.traj_start_pulls = start_pulls
        self.traj_mode_used = mode_label
        self.traj_summary.set("")
        self.start_task("Trajectory", work, progress, done)

    def _show_traj_point(self, index: int):
        """Show trajectory solution `index` on the sliders and in the 3D view."""
        self.traj_traced = [r.state.tip_position for r in self.traj_results[:index + 1]]
        self.set_pulls(self.traj_results[index].pulls_mm)

    def _trajectory_summary(self):
        results = self.traj_results
        if not results:
            return
        tips = np.array([r.state.tip_position for r in results])
        error = np.linalg.norm(tips - self.traj_path[:len(results)], axis=1)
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
            f"Solve time      : {self.traj_time:.1f} s",
        ]
        self.traj_summary.set("\n".join(lines))

    def replay_trajectory(self):
        if not self.traj_results:
            messagebox.showinfo("Replay", "Run a trajectory first.", parent=self.root)
            return
        self.start_animation("Replay", range(len(self.traj_results)), self._show_traj_point)

    def plot_trajectory(self):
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
                axes[3].plot(index, tensions[:, section, tendon], color=SEGMENT_COLORS[section],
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
        FigureCanvasTkAgg(figure, master=window).get_tk_widget().pack(fill="both", expand=True)

    def export_trajectory(self):
        results = self.traj_results
        if not results:
            messagebox.showinfo("Export", "Run a trajectory first.", parent=self.root)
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

    def clear_trajectory(self):
        if self.busy():
            return
        self.traj_path = None
        self.traj_traced, self.traj_results = [], []
        self.traj_summary.set("")
        self.refresh()
        self.status.set("Trajectory cleared.")
