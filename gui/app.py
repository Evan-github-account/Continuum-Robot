"""
Continuum robot simulator - three segments, N tendons each (3N motors).

Tabs (left)                                        Plot area (right)
  Config     - geometry, tendon holes, tension coupling, gravity (Apply / Defaults,
               saved to data/robot_config.json)
  Forward    - one slider per tendon motor; position or tension-follower control
  Inverse    - tip target (position, optionally direction), IK mode, jog tip
  Trajectory - line / square / circle / helix tip paths
  Workspace  - tip positions for random pulls (point cloud, projections)
The plot area shows the 3D view (tip pose, bends, tensions, gravity sag) and the
disk-hole layout. Every tab follows the rules in gui/tasks.py.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from core.robot_config import CONFIG_FILE, RobotConfig, load_and_apply
from core.solver_process import SolverProcess
from core.tendon_model import tendon_angles_deg, tendons_per_segment
from gui.tabs.forward import ForwardTab
from gui.tabs.config import ConfigTab
from gui.tabs.inverse import InverseTab
from gui.tabs.trajectory import TrajectoryTab
from gui.tabs.view import PlotView
from gui.tabs.workspace import WorkspaceTab
from gui.tasks import TaskMixin


class App(TaskMixin, ConfigTab, ForwardTab, InverseTab, TrajectoryTab, WorkspaceTab,
          PlotView):
    """The main window: each tab is a mixin in gui/tabs/, the plot area is PlotView;
    the rules all tabs share (tasks, action rows, layout) are in gui/tasks.py."""

    def __init__(self, root: tk.Tk, config: RobotConfig | None = None):
        self.root = root
        self._task_setup()
        self.solver = SolverProcess()     # IK / workspace run here (responsive window)
        self.solver.start()
        self.config = config if config is not None else RobotConfig()
        self.n = tendons_per_segment()
        self.angles = tendon_angles_deg()
        self.subtitle_text = tk.StringVar()
        width = min(1360, root.winfo_screenwidth() - 40)
        height = min(900, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}+10+10")
        root.minsize(min(1100, width), min(680, height))

        # Left: scrollable control panel (the tabs can be taller than the screen)
        panel_frame = ttk.Frame(root)
        panel_frame.pack(side="left", fill="y")
        canvas = tk.Canvas(panel_frame, width=470, highlightthickness=0)
        scrollbar = ttk.Scrollbar(panel_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="y", expand=True)
        scrollbar.pack(side="right", fill="y")
        panel = ttk.Frame(canvas, padding=12)
        window = canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>",
                   lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        plot_area = ttk.Frame(root, padding=(4, 12, 12, 8))
        plot_area.pack(side="right", fill="both", expand=True)

        ttk.Label(panel, text="Continuum robot simulator",
                  font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Label(panel, textvariable=self.subtitle_text,
                  foreground="#555").pack(anchor="w", pady=(0, 10))
        self.nb = ttk.Notebook(panel)
        self.nb.pack(fill="both", expand=True)
        self._build_geometry_tab()
        self._build_forward_tab()
        self._build_inverse_tab()
        self._build_trajectory_tab()
        self._build_workspace_tab()
        self.nb.select(1)                       # Forward
        self._build_plot(plot_area)

        self._update_layout_texts()
        self.refresh()
        self._draw_hole_layout()
        self._trajectory_initial()

    def _tab(self, title: str) -> ttk.Frame:
        frame = ttk.Frame(self.nb, padding=6)
        frame.columnconfigure(0, weight=1)
        self.nb.add(frame, text=title)
        return frame


def main() -> None:
    root = tk.Tk()
    try:
        config = load_and_apply()
    except ValueError as exc:
        root.withdraw()
        messagebox.showerror("robot_config.json", f"{exc}\n\nFix {CONFIG_FILE} and start again.")
        root.destroy()
        return
    app = App(root, config)
    try:
        root.mainloop()
    finally:
        app.solver.close()


if __name__ == "__main__":
    main()
