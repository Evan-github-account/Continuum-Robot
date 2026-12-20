"""Regression tests of the model, the IK and the settings file (no GUI)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import robot_config, tendon_model as tm  # noqa: E402
from core.tendon_ik import inverse_kinematics  # noqa: E402

LENGTHS = np.array([80.0, 80.0, 80.0])
R, K, EI, T0, T_MIN = 8.0, 5.0, 500.0, 5.0, 0.1


def bends_of(state):
    return np.column_stack((state.bend_angles * np.cos(state.bend_directions),
                            state.bend_angles * np.sin(state.bend_directions))).ravel()


def balance(state, gravity):
    """(|moment residual|, smallest Hessian eigenvalue) of a solved state."""
    b = bends_of(state)
    tensions = state.tendon_tensions_N.ravel()
    q, dq = tm.gravity_moments(b, LENGTHS, gravity, with_jacobian=True)
    g = tm._ROUTING
    residual = np.repeat(EI / LENGTHS, 2) * b - R * g.T @ tensions - q
    taut = tensions > T_MIN + 1e-9
    hessian = np.diag(np.repeat(EI / LENGTHS, 2)) + K * R * R * g[taut].T @ g[taut] - dq
    return np.linalg.norm(residual), np.linalg.eigvalsh(0.5 * (hessian + hessian.T))[0]


class Model(unittest.TestCase):
    def setUp(self):
        tm.set_tendon_layout(3)

    def test_zero_pulls_straight(self):
        state = tm.forward_kinematics(LENGTHS, R, np.zeros((3, 3)))
        np.testing.assert_allclose(state.tip_position, (0, 0, 240), atol=1e-9)
        np.testing.assert_allclose(state.tendon_tensions_N, T0)

    def test_moment_balance_with_slack(self):
        """Large pulls make tendons slack; the balance still holds exactly."""
        rng = np.random.default_rng(0)
        for n in (3, 4):
            tm.set_tendon_layout(n)
            for _ in range(20):
                state = tm.forward_kinematics(LENGTHS, R, rng.uniform(-8, 8, (3, n)))
                residual, eig = balance(state, None)
                self.assertLess(residual, 1e-7)
                self.assertGreater(eig, 0)

    def test_gravity_ends_in_a_stable_equilibrium(self):
        """Pointing up / tilted (buckling possible): every solve converges to a stable
        equilibrium (the old Newton + slack iteration often did not)."""
        rng = np.random.default_rng(3)
        for vector in ((0, 0, -9.81), (6.9, 0, -6.9), (0, -9.81, 0)):
            gravity = tm.GravityLoad(vector, 2.0, 5.0, 6)
            for _ in range(15):
                state = tm.forward_kinematics(LENGTHS, R, rng.uniform(-8, 8, (3, 3)),
                                              gravity=gravity)
                residual, eig = balance(state, gravity)
                self.assertLess(residual, 1e-5)
                self.assertGreater(eig, 0)

    def test_sag_direction(self):
        gravity = tm.GravityLoad((0, -9.81, 0), 2.0, 5.0, 6)
        free = tm.forward_kinematics(LENGTHS, R, np.zeros((3, 3)))
        loaded = tm.forward_kinematics(LENGTHS, R, np.zeros((3, 3)), gravity=gravity)
        sag = loaded.tip_position - free.tip_position
        self.assertLess(sag[1], -1.0)
        self.assertLess(abs(sag[0]), 1e-6)

    def test_sensitivity_matches_finite_differences(self):
        rng = np.random.default_rng(1)
        fixed = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], bool)
        for gravity in (None, tm.GravityLoad((0, -9.81, 0), 2.0, 5.0, 6)):
            for tension_fixed in (None, fixed):
                pulls = rng.uniform(-3, 3, (3, 3))
                t_fixed = None if tension_fixed is None else np.full((3, 3), T0)
                *_, (d_bends, _d_pulls) = tm.solve_equilibrium(
                    LENGTHS, R, pulls, tension_fixed, t_fixed, gravity=gravity,
                    with_sensitivity=True)
                numeric = np.zeros_like(d_bends)
                h = 1e-6
                for j in range(9):
                    e = np.zeros(9)
                    e[j] = h
                    plus = tm.solve_equilibrium(LENGTHS, R, pulls + e.reshape(3, 3),
                                                tension_fixed, t_fixed, gravity=gravity)[0]
                    minus = tm.solve_equilibrium(LENGTHS, R, pulls - e.reshape(3, 3),
                                                 tension_fixed, t_fixed, gravity=gravity)[0]
                    numeric[:, j] = (plus - minus).ravel() / (2 * h)
                np.testing.assert_allclose(d_bends, numeric, atol=1e-4)


class InverseKinematics(unittest.TestCase):
    def setUp(self):
        tm.set_tendon_layout(3)

    def test_modes_reach_a_target(self):
        for mode in ("position", "tension", "follower"):
            result = inverse_kinematics(LENGTHS, R, (20, 15, 230), None, np.zeros((3, 3)),
                                        match_direction=False, mode=mode)
            self.assertTrue(result.target_reached, mode)

    def test_pull_range_bounds_the_solution(self):
        """A target out of reach with +/-2 mm: every pull stays within the range."""
        for mode in ("position", "follower"):
            result = inverse_kinematics(LENGTHS, R, (60, 40, 180), None, np.zeros((3, 3)),
                                        match_direction=False, mode=mode, pull_limit_mm=2.0)
            self.assertLessEqual(np.abs(result.pulls_mm).max(), 2.0, mode)
            self.assertFalse(result.target_reached, mode)

    def test_position_and_direction_with_gravity(self):
        gravity = tm.GravityLoad((0, -9.81, 0), 2.0, 5.0, 6)
        direction = np.array((0.3, 0.2, 0.93))
        result = inverse_kinematics(LENGTHS, R, (20, 15, 230), direction / np.linalg.norm(direction),
                                    np.zeros((3, 3)), gravity=gravity)
        self.assertTrue(result.target_reached)

    def test_follower_rejects_poses_that_buckle(self):
        """Pointing up: follower solutions found by the old solver were unstable once the
        other tendons are servoed to T0; the IK must not report them as reached."""
        gravity = tm.GravityLoad((0, 0, -9.81), 2.0, 5.0, 6)
        result = inverse_kinematics(LENGTHS, R, (20, 15, 230), None, np.zeros((3, 3)),
                                    match_direction=False, mode="follower", gravity=gravity)
        if result.target_reached:
            # if reached, the follower state must be stable
            tensions = result.state.tendon_tensions_N.ravel()
            driven = ~np.isclose(tensions, T0, atol=0.05)
            b = bends_of(result.state)
            _q, dq = tm.gravity_moments(b, LENGTHS, gravity, with_jacobian=True)
            g = tm._ROUTING
            hessian = (np.diag(np.repeat(EI / LENGTHS, 2))
                       + K * R * R * g[driven].T @ g[driven] - dq)
            self.assertGreater(np.linalg.eigvalsh(0.5 * (hessian + hessian.T))[0], 0)

    def test_start_bent_more_than_180_deg(self):
        """Tension / follower mode from a pose with a segment bent past 180 deg (the
        bound of their bend unknowns): the start is clamped, no 'Initial guess is
        outside of provided bounds'."""
        gravity = tm.GravityLoad((0, 0, -9.81), 2.0, 0.0, 6)
        rng = np.random.default_rng(0)
        for _ in range(400):
            pulls = rng.uniform(-20, 20, (3, 3))
            if np.abs(bends_of(tm.forward_kinematics(LENGTHS, R, pulls,
                                                     gravity=gravity))).max() > np.pi:
                break
        else:
            self.skipTest("no start bent past 180 deg found")
        for mode in ("tension", "follower"):
            result = inverse_kinematics(LENGTHS, R, (30, 20, 200), None, pulls,
                                        match_direction=False, mode=mode, gravity=gravity)
            self.assertTrue(result.target_reached, mode)

    def test_solver_process_matches_direct(self):
        from core.solver_process import SolverProcess
        solver = SolverProcess()
        try:
            tm.set_tendon_layout(4)
            direct = inverse_kinematics(LENGTHS, R, (-30, 10, 220), None, np.zeros((3, 4)),
                                        match_direction=False)
            remote = solver.solve(LENGTHS, R, (-30, 10, 220), None, np.zeros((3, 4)),
                                  match_direction=False)
            np.testing.assert_allclose(remote.pulls_mm, direct.pulls_mm)
        finally:
            solver.close()
            tm.set_tendon_layout(3)


class Workspace(unittest.TestCase):
    def setUp(self):
        tm.set_tendon_layout(3)

    def test_samples_are_reproducible_and_consistent(self):
        from core.workspace import merge, sample_workspace
        first = sample_workspace(LENGTHS, R, 40, 20.0, seed=7, chunk=0)
        again = sample_workspace(LENGTHS, R, 40, 20.0, seed=7, chunk=0)
        other = sample_workspace(LENGTHS, R, 40, 20.0, seed=7, chunk=1)
        np.testing.assert_array_equal(first["tip"], again["tip"])
        self.assertFalse(np.allclose(first["tip"], other["tip"]))
        self.assertLessEqual(np.abs(first["pulls"]).max(), 20.0)
        # every sample is the forward kinematics of its pulls
        for k in (0, 13, 39):
            state = tm.forward_kinematics(LENGTHS, R, first["pulls"][k])
            np.testing.assert_allclose(first["tip"][k], state.tip_position, atol=1e-6)
        # the tip can never be farther from the base than the robot is long
        self.assertLessEqual(np.linalg.norm(first["tip"], axis=1).max(), LENGTHS.sum() + 1e-6)
        both = merge([first, other])
        self.assertEqual(len(both["tip"]), 80)
        self.assertEqual(both["pulls"].shape, (80, 3, 3))


class Settings(unittest.TestCase):
    def test_round_trip_and_comments(self):
        config = robot_config.RobotConfig(segment_lengths_mm=(70.0, 80.0, 90.0),
                                          tendons_per_segment=4,
                                          gravity_preset="Custom",
                                          gravity_mps2=(1.0, -2.0, -3.0),
                                          pull_limit_mm=12.5)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "robot_config.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"_comment": "kept"}, handle)
            robot_config.save_config(config, path)
            self.assertEqual(robot_config.load_config(path), config)
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["_comment"], "kept")

    def test_old_file_without_geometry_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "robot_config.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"tendons_per_segment": 4, "segment_angle_offsets_deg": None,
                           "gravity_preset": "No gravity", "gravity_mps2": [0, 0, 0],
                           "disk_mass_g": 2.0, "tip_mass_g": 0.0}, handle)
            config = robot_config.load_config(path)
            self.assertEqual(config.tendons_per_segment, 4)
            self.assertEqual(config.segment_lengths_mm, (80.0, 80.0, 80.0))

    def test_invalid_values_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "robot_config.json")
            for data in ({"disk_radius_mm": 5}, {"tendons_per_segment": 9},
                         {"unknown": 1}, {"pretension_N": 0.01},
                         {"pull_limit_mm": 0}, {"pull_limit_mm": 150}):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                with self.assertRaises(ValueError):
                    robot_config.load_config(path)


if __name__ == "__main__":
    unittest.main()
