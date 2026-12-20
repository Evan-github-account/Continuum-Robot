"""Workspace tab: tip positions for random motor pulls, as a point cloud."""
from __future__ import annotations

import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core.solver_process import Stopped
from core.workspace import COLOR_BY, merge
from gui.common import entry_row, floats

WORKSPACE_COLORMAP = "viridis"
MAX_DRAWN_POINTS = 6000          # more samples are thinned out in the 3D view only


class WorkspaceTab:
    def _build_workspace_tab(self):
        tab = self._tab("Workspace")
        self.ws_parts: list[dict] = []
        self.ws_samples: dict = {}
        self.ws_settings: dict = {}
        self.ws_time = 0.0

        box = ttk.LabelFrame(tab, text=" Sampling ", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        self.ws_count = entry_row(box, 0, "Number of samples", (3000,))
        self.ws_seed = entry_row(box, 1, "Random seed", (1,))

        box = ttk.LabelFrame(tab, text=" Options ", padding=8)
        box.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(box, text="Color by").grid(row=0, column=0, sticky="w", pady=2)
        self.ws_color = tk.StringVar(value=next(iter(COLOR_BY)))
        color_box = ttk.Combobox(box, textvariable=self.ws_color, values=list(COLOR_BY),
                                 state="readonly", width=24)
        color_box.grid(row=0, column=1, sticky="w", padx=(6, 0))
        color_box.bind("<<ComboboxSelected>>", lambda _e: self._workspace_changed_view())
        self.ws_show = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Show in the 3D view", variable=self.ws_show,
                        command=self.refresh).grid(row=1, column=0, columnspan=2,
                                                   sticky="w", pady=(4, 0))

        self._actions(tab, 2, [("▶ Compute", self.compute_workspace), ("■ Stop", None),
                               ("Projections", self.plot_workspace),
                               ("Export CSV...", self.export_workspace),
                               ("Clear", self.clear_workspace)])
        self.ws_summary = self._result(tab, 3)
        self._help(tab, 4,
                   "Every sample sets all motor pulls at random (uniform in the\n"
                   "Config-tab pull range) and solves the equilibrium with the\n"
                   "Config-tab settings, gravity included. The cloud shows where\n"
                   "the tip can go; Projections shows it from the top and the sides.\n"
                   "Apply on the Config tab clears the samples.")

    # ------------------------------------------------------------ compute
    def compute_workspace(self):
        """▶ Compute: sample in chunks in the solver process (background task)."""
        if self.busy():
            return
        try:
            count = int(floats(self.ws_count, "Number of samples")[0])
            seed = int(floats(self.ws_seed, "Random seed")[0])
            if not 10 <= count <= 200000:
                raise ValueError("Number of samples must be between 10 and 200000.")
        except ValueError as exc:
            messagebox.showerror("Workspace", str(exc), parent=self.root)
            return
        c = self.config
        pull_range = c.pull_limit_mm
        kwargs = c.model_kwargs()
        # ~0.5 s per chunk: gravity makes every solve ~10x slower
        chunk = 100 if kwargs["gravity"] is not None else 1000
        parts: list[dict] = []

        def work(task):
            done = 0
            for index, start in enumerate(range(0, count, chunk)):
                if task.stopped:
                    break
                size = min(chunk, count - start)
                try:
                    part = self.solver.call("workspace", c.segment_lengths_mm,
                                            c.tendon_offset_mm, size, pull_range, seed,
                                            chunk=index, should_stop=task.stop.is_set,
                                            **kwargs)
                except Stopped:
                    break
                parts.append(part)
                done += size
                task.report(f"{done}/{count} samples")
            return parts

        def progress(task):
            if len(parts) > len(self.ws_parts):
                self.ws_parts = list(parts)
                self.ws_samples = merge(self.ws_parts)
                self.refresh()

        def done(task, result, error):
            progress(task)
            self.ws_time = task.elapsed
            self._workspace_summary()

        self.ws_parts, self.ws_samples = [], {}
        self.ws_settings = dict(count=count, pull_range=pull_range, seed=seed)
        self.ws_summary.set("")
        self.start_task("Workspace", work, progress, done, interval=150)

    def _workspace_values(self, samples: dict | None = None) -> tuple[np.ndarray, str]:
        """The values of the 'Color by' choice and their axis label."""
        samples = self.ws_samples if samples is None else samples
        key, unit = COLOR_BY[self.ws_color.get()]
        return np.asarray(samples[key], dtype=float), f"{self.ws_color.get()} ({unit})"

    def _workspace_changed_view(self):
        self.refresh()
        self._workspace_summary()

    def _workspace_summary(self):
        s = self.ws_samples
        if not s:
            return
        tips = s["tip"]
        values, label = self._workspace_values()
        n = len(tips)
        lines = [
            f"Samples         : {n}"
            + (f" of {self.ws_settings['count']} (stopped)"
               if n < self.ws_settings.get("count", n) else ""),
            f"Pull range      : +/-{self.ws_settings['pull_range']:g} mm, "
            f"seed {self.ws_settings['seed']}",
            f"x range         : {tips[:, 0].min():7.1f} ... {tips[:, 0].max():6.1f} mm",
            f"y range         : {tips[:, 1].min():7.1f} ... {tips[:, 1].max():6.1f} mm",
            f"z range         : {tips[:, 2].min():7.1f} ... {tips[:, 2].max():6.1f} mm",
            f"Max from axis   : {s['radius'].max():.1f} mm",
            f"Max tip angle   : {s['theta'].max():.1f} deg",
            f"With slack      : {100.0 * np.mean(s['slack'] > 0):.0f} % of the samples",
            f"Color           : {label}, {values.min():.3g} ... {values.max():.3g}",
            f"Solve time      : {self.ws_time:.1f} s",
        ]
        self.ws_summary.set("\n".join(lines))

    def _draw_workspace(self, ax):
        """Add the point cloud to the 3D view (called by PlotView._draw)."""
        if not self.ws_samples or not self.ws_show.get():
            return
        tips = self.ws_samples["tip"]
        values, _label = self._workspace_values()
        if len(tips) > MAX_DRAWN_POINTS:
            keep = np.linspace(0, len(tips) - 1, MAX_DRAWN_POINTS).astype(int)
            tips, values = tips[keep], values[keep]
        ax.scatter(tips[:, 0], tips[:, 1], tips[:, 2], c=values, cmap=WORKSPACE_COLORMAP,
                   s=3, alpha=0.35, depthshade=False, linewidths=0,
                   label=f"Workspace ({self.ws_color.get().lower()})")

    # ------------------------------------------------------------ results
    def plot_workspace(self):
        s = self.ws_samples
        if not s:
            messagebox.showinfo("Projections", "Compute the workspace first.", parent=self.root)
            return
        tips = s["tip"]
        values, label = self._workspace_values()
        order = np.argsort(values)       # high values drawn on top
        window = tk.Toplevel(self.root)
        window.title(f"Workspace - {len(tips)} samples")
        figure = Figure(figsize=(13.0, 4.6), layout="constrained")
        views = (("Top view (x-y)", 0, 1), ("Side view (x-z)", 0, 2), ("Side view (y-z)", 1, 2))
        for k, (title, i, j) in enumerate(views):
            axis = figure.add_subplot(1, 3, k + 1)
            points = axis.scatter(tips[order, i], tips[order, j], c=values[order], s=3,
                                  cmap=WORKSPACE_COLORMAP, linewidths=0)
            axis.plot(0, 0, marker="s", color="#616161", markersize=6)
            axis.set_title(title)
            axis.set_xlabel(f"{'xyz'[i]} (mm)")
            axis.set_ylabel(f"{'xyz'[j]} (mm)")
            axis.set_aspect("equal")
            axis.grid(alpha=0.3)
        figure.colorbar(points, ax=figure.axes, label=label, shrink=0.8)
        FigureCanvasTkAgg(figure, master=window).get_tk_widget().pack(fill="both", expand=True)

    def export_workspace(self):
        s = self.ws_samples
        if not s:
            messagebox.showinfo("Export", "Compute the workspace first.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Export workspace", initialfile="workspace.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        n = s["pulls"].shape[2]
        header = [f"S{a + 1}T{b + 1}_pull_mm" for a in range(3) for b in range(n)]
        header += ["tip_x_mm", "tip_y_mm", "tip_z_mm", "theta_deg", "max_tension_N",
                   "slack_tendons"]
        try:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                for k in range(len(s["tip"])):
                    writer.writerow([f"{v:.4f}" for v in s["pulls"][k].ravel()]
                                    + [f"{v:.4f}" for v in s["tip"][k]]
                                    + [f"{s['theta'][k]:.3f}", f"{s['max_tension'][k]:.4f}",
                                       str(int(s["slack"][k]))])
        except OSError as exc:
            messagebox.showerror("Export", str(exc), parent=self.root)
            return
        self.status.set(f"{len(s['tip'])} workspace samples exported to {path}.")

    def clear_workspace(self, quiet: bool = False):
        if not quiet and self.busy():
            return
        had = bool(self.ws_samples)
        self.ws_parts, self.ws_samples = [], {}
        self.ws_summary.set("")
        if not quiet:
            self.refresh()
            self.status.set("Workspace cleared.")
        return had
