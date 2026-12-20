"""
Continuum robot simulator (3 segments, N tendons each) - entry point.

Project layout (details in README.md)
  core/   model: equilibrium and forward kinematics (tendon_model), inverse
          kinematics (tendon_ik), settings file (robot_config)
  gui/    Tkinter interface (app = main window, tabs/ = one module per tab,
          tasks = the rules every tab follows)
  data/   robot_config.json, written by Apply in the Config tab
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    # The IK worker process (multiprocessing, spawn) also imports this file, as
    # __mp_main__: everything below runs only in the GUI process.
    import multiprocessing
    multiprocessing.freeze_support()

    # Under pythonw.exe there is no console: send output/errors to a log file
    if sys.stderr is None:
        _log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.log"),
                    "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = _log

    from gui.app import main

    main()
