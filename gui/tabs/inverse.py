"""Inverse tab: tip target (position, optionally direction), IK mode, jog tip."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from core.solver_process import Stopped
from core.tendon_ik import REACH_DIRECTION_TOL_DEG, REACH_POSITION_TOL_MM
from gui.common import (
    IK_MODE_LABELS, IK_TARGET_LABELS, direction_angles, direction_vector, floats,
)

JOG_REPEAT_DELAY_MS = 400
JOG_REPEAT_INTERVAL_MS = 60


class InverseTab:
    def _build_inverse_tab(self):
        tab = self._tab("Inverse")
        box = ttk.LabelFrame(tab, text=" Target ", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        self.ik_position_vars = [tk.StringVar(value=v) for v in ("20", "15", "238")]
        ttk.Label(box, text="Tip x y z (mm)").grid(row=0, column=0, sticky="w")
        for column, var in enumerate(self.ik_position_vars, start=1):
            ttk.Entry(box, textvariable=var, width=8, justify="right").grid(
                row=0, column=column, padx=(4, 0), pady=2)
        self.ik_target = tk.StringVar(value=IK_TARGET_LABELS[1])
        ttk.Label(box, text="Target").grid(row=1, column=0, sticky="w", pady=(4, 0))
        target_box = ttk.Combobox(box, textvariable=self.ik_target, values=IK_TARGET_LABELS,
                                  state="readonly", width=24)
        target_box.grid(row=1, column=1, columnspan=3, sticky="w", pady=(4, 0))
        target_box.bind("<<ComboboxSelected>>", lambda _e: self._toggle_orientation_fields())
        self.ik_direction_vars = [tk.StringVar(value="15"), tk.StringVar(value="45")]
        ttk.Label(box, text="theta, phi (deg)").grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.ik_direction_entries = []
        for column, var in enumerate(self.ik_direction_vars, start=1):
            entry = ttk.Entry(box, textvariable=var, width=8, justify="right")
            entry.grid(row=2, column=column, padx=(4, 0), pady=(4, 0))
            self.ik_direction_entries.append(entry)

        box = ttk.LabelFrame(tab, text=" Options ", padding=8)
        box.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.ik_mode = tk.StringVar(value=next(iter(IK_MODE_LABELS)))
        ttk.Label(box, text="IK mode").grid(row=0, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.ik_mode, values=list(IK_MODE_LABELS),
                     state="readonly", width=30).grid(row=0, column=1, sticky="w", padx=(6, 0))

        self._actions(tab, 2, [("▶ Solve", self.solve_ik), ("■ Stop", None),
                               ("Use current tip", self.use_current_tip),
                               ("Clear", self._ik_clear)])
        self.ik_result = self._result(tab, 3)

        box = ttk.LabelFrame(tab, text=" Jog tip (base frame) ", padding=8)
        box.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.jog_step = tk.StringVar(value="5")
        ttk.Label(box, text="Step (mm)").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(box, textvariable=self.jog_step, from_=0.1, to=50.0, increment=1.0,
                    width=6).grid(row=0, column=1, sticky="w", pady=(0, 4))
        for text, axis, sign, row, column in (
            ("Forward +X", 0, 1, 1, 1), ("Left +Y", 1, 1, 2, 0),
            ("Right -Y", 1, -1, 2, 2), ("Back -X", 0, -1, 3, 1),
            ("Up +Z", 2, 1, 1, 3), ("Down -Z", 2, -1, 3, 3),
        ):
            button = ttk.Button(box, text=text, width=11)
            button.grid(row=row, column=column, padx=(8 if column == 3 else 1, 1), pady=1)
            # Press and hold to keep jogging; release to stop.
            button.bind("<ButtonPress-1>", lambda _e, a=axis, s=sign: self._start_jog(a, s))
            button.bind("<ButtonRelease-1>", lambda _e: self._stop_jog())
            button.bind("<KeyPress-space>", lambda _e, a=axis, s=sign: self._start_jog(a, s))
            button.bind("<KeyRelease-space>", lambda _e: self._stop_jog())
            self._action_buttons.append((button, "run"))
        self._jog_held = None
        self._jog_job = None
        self.inverse_help_text = tk.StringVar()
        ttk.Label(tab, textvariable=self.inverse_help_text, foreground="#555",
                  justify="left").grid(row=5, column=0, sticky="w", pady=(8, 0))
        self._toggle_orientation_fields()

    def _match_direction(self) -> bool:
        return self.ik_target.get() == IK_TARGET_LABELS[1]

    def _toggle_orientation_fields(self):
        state = "normal" if self._match_direction() else "disabled"
        for entry in self.ik_direction_entries:
            entry.configure(state=state)

    def use_current_tip(self):
        """Copy the current tip position / direction into the target fields."""
        try:
            state, _sag = self._compute_state()
        except (ValueError, np.linalg.LinAlgError):
            return
        for var, value in zip(self.ik_position_vars, state.tip_position):
            var.set(f"{value:.2f}")
        for var, value in zip(self.ik_direction_vars, direction_angles(state.tip_direction)):
            var.set(f"{value:.2f}")

    def _ik_clear(self):
        self.ik_result.set("")

    # ------------------------------------------------------------ solve
    def _ik_request(self):
        """(target, direction or None, mode) from the fields (ValueError if invalid)."""
        target = np.array(floats(self.ik_position_vars, "Target x y z"))
        direction = None
        if self._match_direction():
            direction = direction_vector(*floats(self.ik_direction_vars, "theta, phi"))
        return target, direction, IK_MODE_LABELS[self.ik_mode.get()]

    def _ik_work(self, target, direction, mode, start_pulls):
        """work(task) for start_task: the IK in the solver process (None if stopped)."""
        c = self.config

        def work(task):
            try:
                return self.solver.solve(
                    c.segment_lengths_mm, c.tendon_offset_mm, target, direction, start_pulls,
                    match_direction=direction is not None, mode=mode,
                    should_stop=task.stop.is_set, **c.ik_kwargs())
            except Stopped:
                return None
        return work

    def solve_ik(self):
        """▶ Solve: IK from the current pulls, as a background task."""
        try:
            target, direction, mode = self._ik_request()
        except ValueError as exc:
            messagebox.showerror("Invalid IK target", str(exc), parent=self.root)
            return
        start = self._pull_values()

        def done(task, result, error):
            if result is not None and not task.stopped:
                self._show_ik(result, start)
                if not result.target_reached:
                    self._show_unreachable(result, target)

        self.start_task("Solve IK", self._ik_work(target, direction, mode, start),
                        on_done=done)

    def _show_ik(self, result, previous_pulls):
        self.set_pulls(result.pulls_mm)
        if result.target_reached:
            label = "Target reached"
        elif result.optimizer_success:
            label = "Closest bounded solution; target not fully reached"
        else:
            label = "Solver stopped before convergence"
        lines = [f"[{result.mode}] {label}.",
                 f"Position error  : {result.position_error_mm:.3f} mm"]
        if result.direction_error_deg is not None:
            lines.append(f"Direction error : {result.direction_error_deg:.2f} deg")
        final = self._pull_values()
        delta = final - np.asarray(previous_pulls)
        lines += ["", "Motor pulls (mm)       final   (move)"]
        for section in range(3):
            for tendon in range(self.n):
                angle = self.angles[section][tendon]
                lines.append(f"S{section + 1} T{tendon + 1} ({angle:3.0f}\N{DEGREE SIGN})"
                             f"        {final[section, tendon]:+7.2f}  "
                             f"({delta[section, tendon]:+7.2f})")
        lines.append("+ = pull in (shorten), - = pay out")
        self.ik_result.set("\n".join(lines))

    def _show_unreachable(self, result, target_position):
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
        total_length = sum(self.config.segment_lengths_mm)
        if float(np.linalg.norm(target_position)) > total_length:
            reasons.append(f"The target is {np.linalg.norm(target_position):.1f} mm from "
                           f"the base, farther than the robot length ({total_length:g} mm).")
        limit = self.config.pull_limit_mm
        if np.any(np.abs(result.pulls_mm) >= limit - 0.01):
            reasons.append(f"Some pulls are at the \u00b1{limit:g} mm limit: the "
                           "target is probably outside the workspace.")
        if result.mode == "follower":
            reasons.append("Follower mode reaches fewer poses (and none where the "
                           "robot would buckle under gravity); try Position or Tension mode.")
        if direction_bad:
            reasons.append("The position alone may be reachable; try Target = "
                           "Position only, or another direction.")
        if not result.optimizer_success:
            reasons.append("The solver stopped before converging; press Solve "
                           "again to continue from here.")
        if not reasons:
            reasons.append("The target is probably outside the workspace (bending "
                           "shortens the robot, so points near full length are "
                           "hard to reach); try a closer target.")
        lines += ["", "Possible causes:"] + [f"- {reason}" for reason in reasons]
        lines += ["", "The sliders show the closest solution found."]
        messagebox.showwarning("Target unreachable", "\n".join(lines), parent=self.root)

    # ------------------------------------------------------------ jog
    def _start_jog(self, axis: int, sign: int):
        """Button pressed: jog once, then keep jogging while it is held."""
        if self.task is not None and not self.task.animation:
            return
        self._jog_held = (axis, sign)
        self._jog_once(first=True)

    def _stop_jog(self):
        self._jog_held = None
        if self._jog_job is not None:
            self.root.after_cancel(self._jog_job)
            self._jog_job = None

    def _jog_once(self, first: bool = False):
        """Move the target one step from the current tip and solve (a task)."""
        self._jog_job = None
        if self._jog_held is None:
            return
        axis, sign = self._jog_held
        try:
            step = float(self.jog_step.get())
            if not math.isfinite(step) or step <= 0:
                raise ValueError("Jog step must be a positive number.")
            state, _sag = self._compute_state()
            _target, direction, mode = self._ik_request()
        except (ValueError, np.linalg.LinAlgError) as exc:
            self._stop_jog()
            messagebox.showerror("Jog", str(exc), parent=self.root)
            return
        start_tip = np.array(state.tip_position, dtype=float)
        target = start_tip.copy()
        target[axis] += sign * step
        for var, value in zip(self.ik_position_vars, target):
            var.set(f"{value:.2f}")
        start = self._pull_values()

        def done(task, result, error):
            if result is None or task.stopped:
                self._stop_jog()
                return
            self._show_ik(result, start)
            if not result.target_reached:
                # Stop repeating before the modal box takes the mouse release.
                self._stop_jog()
                self._show_unreachable(result, target)
                return
            moved = float(result.state.tip_position[axis] - start_tip[axis]) * sign
            if moved < 0.5 * step:
                # Within tolerance but the tip barely moves: the workspace edge.
                self._stop_jog()
                messagebox.showwarning(
                    "Cannot move further",
                    f"The tip cannot move further along {'+' if sign > 0 else '-'}"
                    f"{'XYZ'[axis]}: it moved {moved:.2f} mm of the {step:g} mm step.\n\n"
                    "It is at the edge of the workspace in this direction.",
                    parent=self.root)
                return
            if self._jog_held is not None:
                delay = JOG_REPEAT_DELAY_MS if first else JOG_REPEAT_INTERVAL_MS
                self._jog_job = self.root.after(delay, self._jog_once)

        if self.start_task("Jog tip", self._ik_work(target, direction, mode, start),
                           on_done=done) is None:
            self._stop_jog()
