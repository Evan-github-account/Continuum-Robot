"""Smoke test of the simulator window and the shared task flow (needs a display)."""
import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Gui(unittest.TestCase):
    def test_tabs_tasks_and_settings(self):
        import tkinter as tk
        from tkinter import messagebox
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"no display: {exc}")
        from core import tendon_model
        from core.robot_config import RobotConfig
        from gui.app import App
        tendon_model.set_tendon_layout(3)
        app = App(root, RobotConfig())
        saved = []

        def buttons(kind):
            return {str(b.cget("state")) for b, k in app._action_buttons if k == kind}

        def wait():
            start = time.time()
            while app.task is not None and time.time() - start < 120:
                root.update()
                time.sleep(0.02)

        def press(text):
            next(b for b, _k in app._action_buttons if b.cget("text") == text).invoke()
            root.update()

        try:
            with mock.patch("gui.tabs.config.save_config", saved.append):
                root.update()
                self.assertEqual([app.nb.tab(i, "text") for i in range(5)],
                                 ["Config", "Forward", "Inverse", "Trajectory", "Workspace"])
                self.assertEqual((buttons("run"), buttons("stop")), ({"normal"}, {"disabled"}))

                app.solve_ik()                           # a background task
                self.assertEqual((buttons("run"), buttons("stop")), ({"disabled"}, {"normal"}))
                with mock.patch.object(messagebox, "showinfo") as info:
                    app.run_trajectory()                 # refused while a task runs
                    info.assert_called_once()
                wait()
                self.assertIn("Target reached", app.ik_result.get())

                app.traj_points[0].set("2000")
                app.run_trajectory()
                root.after(400, app.stop_task)           # like a click on Stop
                wait()
                self.assertLess(len(app.traj_results), 2000)
                self.assertIn("stopped", app.status.get())

                app.ws_count[0].set("200")               # Workspace tab
                app.compute_workspace()
                wait()
                self.assertEqual(len(app.ws_samples["tip"]), 200)

                # settings are used only after Apply
                app.length_vars[0].set("90")
                self.assertEqual(app.config.segment_lengths_mm[0], 80.0)
                press("Apply")
                self.assertEqual(app.config.segment_lengths_mm[0], 90.0)
                self.assertEqual(app.ws_samples, {})     # cleared: old geometry
                app.pull_limit.set("1")                  # pull range: sliders clamp
                press("Apply")
                self.assertEqual(float(app.pulls[0][0].cget("to")), 1.0)
                self.assertLessEqual(abs(app._pull_values()).max(), 1.0)
                app.tendon_count.set("4")
                app._toggle_even_offsets()
                press("Apply")
                self.assertEqual([len(s) for s in app.pulls], [4, 4, 4])
                press("Defaults")
                self.assertEqual(app.config, RobotConfig())
                self.assertEqual(len(saved), 4)
        finally:
            root.destroy()
            app.solver.close()
            tendon_model.set_tendon_layout(3)


if __name__ == "__main__":
    unittest.main()
