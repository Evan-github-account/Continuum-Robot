"""Forward tab: one slider per tendon motor, position or tension-follower control."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np

from core.tendon_model import follower_pulls
from gui.common import SEGMENT_COLORS, default_pulls


class ForwardTab:
    def _build_forward_tab(self):
        tab = self._tab("Forward")
        header = ttk.Frame(tab)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(header, text="Tendon pulls (mm)",
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        self.pull_step = tk.StringVar(value="0.5")
        ttk.Label(header, text="Step").pack(side="left", padx=(12, 3))
        ttk.Spinbox(header, textvariable=self.pull_step, from_=0.01, to=10.0,
                    increment=0.1, width=6).pack(side="left")

        self.segment_tabs = ttk.Notebook(tab)
        self.segment_tabs.grid(row=1, column=0, sticky="ew")
        self.pulls: list[list[tk.Scale]] = []
        self._setting_ik = False
        self._build_pull_sliders()

        box = ttk.LabelFrame(tab, text=" Options ", padding=(6, 3))
        box.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.control_mode = tk.StringVar(value="position")
        ttk.Radiobutton(box, text="Position control (other motors hold position)",
                        variable=self.control_mode, value="position").pack(anchor="w")
        ttk.Radiobutton(box, text="Tension follower (other tendons hold T0)",
                        variable=self.control_mode, value="follower").pack(anchor="w")

        self._actions(tab, 3, [("Reset pulls", self.reset_pulls)])
        self.forward_help_text = tk.StringVar()
        ttk.Label(tab, textvariable=self.forward_help_text, foreground="#555",
                  justify="left").grid(row=4, column=0, sticky="w", pady=(8, 0))

    def _build_pull_sliders(self):
        """(Re)build the per-segment pull sliders for the current tendon layout."""
        for tab in self.segment_tabs.tabs():
            self.segment_tabs.nametowidget(tab).destroy()
        self.pulls = []
        # Tk Scale commands fire at idle time after programmatic set(); remember
        # those values so they are not mistaken for user-driven changes.
        self._programmatic: dict[tuple[int, int], float] = {}
        limit = self.config.pull_limit_mm
        startup_pulls = np.clip(default_pulls(), -limit, limit)
        for section in range(3):
            tab = ttk.Frame(self.segment_tabs, padding=(5, 6))
            self.segment_tabs.add(tab, text=f"Segment {section + 1}")
            ttk.Label(tab, text=f"Segment {section + 1}", foreground=SEGMENT_COLORS[section],
                      font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 3))
            scales = []
            for tendon, angle in enumerate(self.angles[section]):
                row = ttk.Frame(tab)
                row.pack(fill="x", pady=2)
                ttk.Label(row, text=f"Tendon {tendon + 1} ({angle:g}\N{DEGREE SIGN})",
                          width=16).pack(side="left")
                tk.Button(row, text="-", width=2, repeatdelay=400, repeatinterval=80,
                          command=lambda s=section, t=tendon: self.jog_pull(s, t, -1),
                          ).pack(side="left", padx=(0, 2))
                scale = tk.Scale(
                    row, from_=-limit, to=limit, resolution=0.01,
                    orient="horizontal", length=180, showvalue=True,
                    command=lambda _v, s=section, t=tendon: self._on_pull_change(s, t))
                scale.set(startup_pulls[section][tendon])
                if scale.get() != 0.0:
                    self._programmatic[(section, tendon)] = scale.get()
                scale.pack(side="left", fill="x", expand=True)
                tk.Button(row, text="+", width=2, repeatdelay=400, repeatinterval=80,
                          command=lambda s=section, t=tendon: self.jog_pull(s, t, 1),
                          ).pack(side="left", padx=(2, 0))
                scales.append(scale)
            self.pulls.append(scales)

    # ------------------------------------------------------------ pulls
    def _pull_values(self) -> np.ndarray:
        return np.array([[scale.get() for scale in segment] for segment in self.pulls])

    def _set_scale(self, section: int, tendon: int, value: float):
        scale = self.pulls[section][tendon]
        previous = scale.get()
        scale.set(value)
        if scale.get() != previous:
            self._programmatic[(section, tendon)] = scale.get()

    def set_pulls(self, pulls):
        """Show the pulls on the sliders and redraw (IK, trajectory, replay)."""
        self._setting_ik = True
        try:
            for section, values in enumerate(np.asarray(pulls)):
                for tendon, value in enumerate(values):
                    self._set_scale(section, tendon, float(value))
        finally:
            self._setting_ik = False
        self.refresh()

    def _on_pull_change(self, section: int, tendon: int):
        if tendon >= len(self.pulls[section]):
            return  # a slider from a previous tendon layout
        expected = self._programmatic.pop((section, tendon), None)
        if expected is not None and self.pulls[section][tendon].get() == expected:
            return  # set by code (IK, follower, reset, trajectory), which redraws itself
        if self.control_mode.get() == "follower":
            self._apply_follower(section, tendon)
        self._request_refresh()

    def _request_refresh(self):
        """Redraw once when Tk is idle; merges the many events of a slider drag."""
        if getattr(self, "_refresh_job", None) is None:
            self._refresh_job = self.root.after_idle(self._run_requested_refresh)

    def _run_requested_refresh(self):
        self._refresh_job = None
        self.refresh()

    def _apply_follower(self, section: int, tendon: int):
        c = self.config
        try:
            pulls = follower_pulls(
                self._pull_values(), section, tendon, c.segment_lengths_mm,
                c.tendon_offset_mm, c.tendon_stiffness_N_per_mm, c.bending_stiffness_Nmm2,
                c.pretension_N, c.minimum_tension_N, gravity=c.gravity_load())
        except (ValueError, np.linalg.LinAlgError):
            return
        for other in range(self.n):
            if other != tendon:
                limit = c.pull_limit_mm
                value = min(limit, max(-limit, float(pulls[section, other])))
                self._set_scale(section, other, round(value, 2))

    def reset_pulls(self):
        """All pulls 0 (straight robot without gravity)."""
        if not self.busy():
            self.set_pulls(np.zeros((3, self.n)))

    def jog_pull(self, section: int, tendon: int, direction: int):
        if self.task is not None and not self.task.animation:
            return
        try:
            step = float(self.pull_step.get())
            if not math.isfinite(step) or step <= 0:
                raise ValueError
        except ValueError:
            self.status.set("Pull step must be a positive number.")
            return
        scale = self.pulls[section][tendon]
        limit = self.config.pull_limit_mm
        value = min(limit, max(-limit, scale.get() + direction * step))
        self._set_scale(section, tendon, round(value, 2))
        if self.control_mode.get() == "follower":
            self._apply_follower(section, tendon)
        self.refresh()
