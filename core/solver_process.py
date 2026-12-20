"""Inverse kinematics (and workspace sampling) in a separate process.

The solvers are pure Python / numpy and hold the GIL almost all the time: run in a
thread of the GUI process it slows every redraw of the window down ~8x. Here
it runs in one persistent worker process instead; the calling thread only
waits on a pipe (without the GIL), so the window stays responsive, and a
solve can be stopped at once by ending the process (it is restarted on the
next call).
"""
from __future__ import annotations

import multiprocessing as mp
import threading

from core import tendon_model
from core.tendon_ik import IKResult, inverse_kinematics
from core.workspace import sample_workspace

# Functions the worker process can run, by name
FUNCTIONS = {"ik": inverse_kinematics, "workspace": sample_workspace}


class Stopped(Exception):
    """The solve was stopped (the worker process was ended)."""


def _serve(connection) -> None:
    """Worker loop: (layout, function name, args, kwargs) -> result or the exception."""
    current = None
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        if request is None:
            return
        layout, name, args, kwargs = request
        try:
            if layout != current:
                tendon_model.set_tendon_layout(*layout)
                current = layout
            reply = (True, FUNCTIONS[name](*args, **kwargs))
        except Exception as exc:  # sent back and raised in the caller
            reply = (False, exc)
        connection.send(reply)


class SolverProcess:
    """One worker process for the solvers; start() it early (imports take about
    a second), call solve() / call() from any thread, close() at the end."""

    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        self._connection = None

    def start(self) -> None:
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self._process = context.Process(target=_serve, args=(child,), daemon=True,
                                        name="ik-solver")
        self._process.start()
        child.close()
        self._connection = parent

    def solve(self, *args, should_stop=None, **kwargs) -> IKResult:
        """inverse_kinematics(*args, **kwargs) in the worker process."""
        return self.call("ik", *args, should_stop=should_stop, **kwargs)

    def call(self, name: str, *args, should_stop=None, **kwargs):
        """FUNCTIONS[name](*args, **kwargs) in the worker process, with the current
        tendon layout. Raises Stopped when should_stop() turns True."""
        layout = (tendon_model.TENDONS_PER_SEGMENT,
                  tuple(tendon_model.SEGMENT_ANGLE_OFFSETS_DEG))
        with self._lock:
            self._start()
            connection = self._connection
            connection.send((layout, name, args, kwargs))
            while not connection.poll(0.05):
                if should_stop is not None and should_stop():
                    self._kill()
                    raise Stopped()
                if not self._process.is_alive():
                    self._process = None
                    raise RuntimeError("The solver process ended unexpectedly.")
            ok, value = connection.recv()
        if not ok:
            raise value
        return value

    def _kill(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.join(timeout=5)
        self._process = None
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def close(self) -> None:
        with self._lock:
            if self._connection is not None and self._process is not None:
                try:
                    self._connection.send(None)
                    self._process.join(timeout=2)
                except (OSError, ValueError):
                    pass
            self._kill()
