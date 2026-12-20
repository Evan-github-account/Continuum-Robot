# Tendon-Driven Continuum Robot Simulator

Simulator for a three-segment, disk-spacer continuum robot driven by tendons:
N tendons per segment (3 by default, up to 6), so 3N motors.

* **Fully coupled model**: every tendon runs from its motor through the disks of all
  proximal segments and ends at its own segment, so every pull changes every segment's
  bend and every tendon's tension. Constant curvature per segment, elastic tendons
  with pretension and a minimum tension (slack), optional gravity (any mounting) and
  a tip payload.
* **Forward control**: one slider per motor, position control or tension follower.
* **Inverse kinematics** with three modes (all pulls free / only the needed tendons
  above pretension / one driven tendon per segment), optional tip direction, jog tip.
* **Trajectories**: line, square, circle, helix; pull / tension / error plots and CSV
  export for the motors.
* **Workspace**: tip positions for thousands of random pull settings as a point cloud
  in the 3D view and in top / side projections, colored by height, distance from the
  axis, tip angle, largest tension or slack tendons.

![Simulator: Trajectory tab after the default circle (radius 100 mm around (0, 0, 180)), 3D view with the tip trace](docs/images/screenshot.png)

---

## Contents

1. [Quick start](#quick-start)
2. [Project layout](#project-layout)
3. [Conventions](#conventions)
4. [How every tab works](#how-every-tab-works)
5. [The tabs](#the-tabs)
6. [The model](#the-model)
7. [Inverse kinematics](#inverse-kinematics)
8. [Settings file](#settings-file)
9. [Using the code without the GUI](#using-the-code-without-the-gui)
10. [Tests and packing](#tests-and-packing)
11. [Troubleshooting](#troubleshooting)
12. [Limitations](#limitations)

---

## Quick start

**Requirements**: Windows, Python 3.10 or newer on the PATH (the `py` launcher or
`python`). The packages are in `requirements.txt` (numpy, scipy, matplotlib).

| To | Double-click | Notes |
|---|---|---|
| Start the simulator | `run.bat` | the first run creates `.venv` and installs the requirements |
| Pack the project as a zip | `pack.bat` | writes `..\continum_robot_YYYYMMDD_HHMM.zip` without `.venv`, caches and logs |

`run.bat` calls `tools\setup_venv.bat`, which re-installs the requirements only when
`requirements.txt` has changed. The window starts without a console; errors are
written to `main.log` in the project folder.

Manual start (any OS with Tk):

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

---

## Project layout

```
continum robot/
├─ main.py              entry point (run.bat starts this)
├─ run.bat              one-click launcher
├─ pack.bat             one-click packing -> ..\continum_robot_YYYYMMDD_HHMM.zip
├─ requirements.txt
├─ core/                model and solvers (no GUI)
│   ├─ tendon_model.py  tendon layout, equilibrium (energy minimization), forward
│   │                   kinematics, gravity, follower pulls, sensitivities
│   ├─ tendon_ik.py     inverse kinematics (position / tension / follower modes)
│   ├─ workspace.py     workspace sampling (random pulls -> tip poses)
│   ├─ solver_process.py  runs the IK and the sampling in a separate process
│   │                   (responsive window, Stop)
│   └─ robot_config.py  reads / writes data/robot_config.json
├─ gui/                 Tkinter interface
│   ├─ app.py           main window: combines the tabs, main()
│   ├─ tasks.py         the rules every tab follows (background tasks, Stop, button
│   │                   rows, Apply / Defaults, layout helpers)
│   ├─ common.py        colors, presets, shared helpers
│   └─ tabs/            config, forward, inverse, trajectory, workspace (one module
│                       per tab) + view.py (3D view and disk-hole layout)
├─ data/
│   └─ robot_config.json  all Config-tab settings (Config -> Apply)
├─ docs/images/         pictures used in this README
├─ tests/               regression tests
└─ tools/
    ├─ setup_venv.bat   creates .venv / installs the requirements (used by run.bat)
    └─ pack.py          the packing script behind pack.bat
```

---

## Conventions

* **Base frame**: origin at the center of the base plate, **+Z = robot axis at the
  base**, X / Y across it. The 3D view shows the base as a gray plate at z = 0.
* **Units**: mm, deg, N, g (masses), m/s^2 (gravity).
* **Segments**: S1 = base segment, S3 = tip segment. Tendon `SsTt` is tendon t of
  segment s; it ends at the distal end of segment s.
* **Tendon angles**: tendon t of segment s sits at `offset_s + t * 360/N` degrees
  around the backbone, at the tendon-hole radius. Default offsets spread all 3N
  tendons evenly: 360/(3N) degrees between segments (N = 3: S1 0/120/240, S2
  40/160/280, S3 80/200/320; N = 4: S1 0/90/180/270, S2 30/120/210/300, S3
  60/150/240/330). Disk holes: S1 disks have 3N holes, S2 2N, S3 N.
* **Pulls**: motor position of each tendon, within +/- the pull range (Config tab,
  default 20 mm); **+ = pull in (shorten)**, - = pay out. Zero pulls = pretension
  T0 in every tendon = straight robot without gravity.
* **Tip direction**: theta = angle of the tip z-axis from +Z, phi = azimuth from +X.

---

## How every tab works

All tabs follow the same rules (implemented once, in `gui/tasks.py`):

**Long computations run as background tasks**: ▶ Solve and Jog (Inverse), ▶ Run
and Replay (Trajectory), ▶ Compute (Workspace).

* the window stays responsive while they run (the IK and the workspace sampling run
  in a separate process);
* the status bar shows the progress and the elapsed time, and at the end
  *finished / stopped / failed (time)*;
* **one task at a time**: starting another one while a task runs is refused with a
  message (a running replay is simply stopped instead);
* **■ Stop** stops the running task at once, also in the middle of a long IK solve;
* while a task runs, every action button is disabled except ■ Stop.

**Action rows** always have the same order (each section shows only the buttons it
needs):

```
▶ <main action>   ■ Stop   Replay   Pull plot   Export ...   Clear
```

▶ marks the main action of a section, and a button ending in `...` opens a dialog.

**Settings** (the Config tab) have **Apply** and **Defaults**. The values typed on
the Config tab are used **only after Apply**: after an edit, an orange
**● not applied** appears next to the buttons until you press Apply (if a value is
invalid, an error is shown and the marker stays). Apply saves all settings to
`data/robot_config.json`, which is loaded at the next start.

**Layout** of every tab: input sections, then options, the action row, the result
text (monospace), and gray help text at the bottom.

**Plot area** (right): **3D view** (drag to rotate, mouse wheel or *Zoom + / -*,
*Reset view*) and **Disk holes**. Above the 3D view: tip position and tip z-axis
(theta, phi). Below it: per segment the bend angle, bend direction and tendon
tensions, the gravity setting and the tip sag compared with no gravity.

---

## The tabs

### Config

* **Robot geometry**: the three segment lengths, tendon-hole radius (distance of the
  tendons from the backbone), disk radius, disks per segment (2-30), and the pull
  range +/- (mm, default 20, at most 100): the limit of the Forward sliders, the IK
  and the workspace samples. Changing it clamps the current pulls into the range.
* **Tendon holes**: tendons (holes) per segment (3-6); *Spread segments evenly* fills
  in the default segment offsets, or untick it and type three offsets (deg). Offsets
  that put two tendons into one hole are rejected.
* **Tension coupling** (editable demonstration values): tendon stiffness k (N/mm),
  backbone bending stiffness EI (N mm^2), pretension T0 (N), minimum tension (N).
* **Gravity (mounting)**: *Mounting* is a preset (no gravity, pointing up / down,
  horizontal with gravity along +/-x or +/-y) or *Custom*; the x / y / z fields hold
  the gravity vector in the base frame. Choosing a preset fills the fields; typing
  any vector, for example (0, -6.937, -6.937) for a robot tilted 45 degrees, switches
  Mounting to Custom (or to the preset the vector matches). Also the mass per disk
  (backbone mass included) and a tip payload.
* **Apply** checks everything, rebuilds what depends on it (sliders, disk-hole plot,
  3D view) and saves `data/robot_config.json`. Changing the hole layout resets the
  pulls to the startup bend (segment s bends toward its tendon s) and clears the
  trajectory; a smaller pull range clamps the current pulls; any change clears the
  workspace samples (they belong to the old settings). **Defaults** restores the
  example robot (3 x 80 mm, 3 tendons per segment, no gravity) and applies it.

### Forward

One slider per tendon motor, on a sub-tab per segment, with **- / +** buttons for the
*Step* (hold to repeat). **Options**:

* **Position control**: each slider is a motor position. Moving one tendon does not
  move the other motors, so their tensions change instead.
* **Tension follower**: the moved tendon is the driven tendon; the other motors of
  that segment pay out or take in so their tendons stay at pretension T0 (their
  sliders update automatically). Motors of the other segments hold position.

**Reset pulls** sets all pulls to zero.

### Inverse

**Target**: tip x y z (mm), *Position only* or *Position + direction* (theta, phi).
**Options**: the IK mode (see [Inverse kinematics](#inverse-kinematics)).

* **▶ Solve** solves from the current pulls. The result lists the mode, the
  position / direction error and all 3N final pulls with the move from the pulls
  before solving. The sliders show the solution.
* If the tip misses the target by more than 1 mm (or 2 deg in direction), a **Target
  unreachable** box shows the target, the closest tip reached, the errors and likely
  causes (target farther than the robot length, pulls at the pull-range limit, follower
  mode, the direction, or a solver that did not converge); the sliders keep the
  closest solution.
* **Use current tip** copies the current tip position and direction into the target;
  **Clear** clears the result.
* **Jog tip**: moves the target one step (mm) from the current tip along a base axis
  (Forward / Back = +/-X, Left / Right = +/-Y, Up / Down = +/-Z) and solves with the
  selected mode and target type. **Hold a button to keep moving** (after a short
  delay, one solve per step); it stops when the button is released, when ■ Stop is
  pressed, when the target cannot be reached (the Target unreachable box), or when
  the tip stops moving at the workspace edge (a *Cannot move further* box).

### Trajectory

**Path**: Line (start, end, optionally go and come back), Square (center, side, tilt
about x), Circle (center, radius, tilt) or Helix (bottom center, radius, pitch, turns,
axis tilt), and the number of points. At start the path is a **circle of radius
100 mm around (0, 0, 180) mm**, in a plane normal to +Z (40 points; the example robot
reaches it in every IK mode). *Preview path* draws it; *Use current tip* centers the
shapes on the current tip. **Options**: IK mode, keep the tip direction
constant (theta, phi).

* **▶ Run** solves the points one after the other, each starting from the previous
  solution (the pulls change smoothly); the 3D view shows the path (dashed) and the
  tip trace while it runs.
* **Replay** shows the result again; **Pull plot** plots the pulls of every segment,
  all tensions and the position error per point.
* The result lists the reached points, position RMSE, maximum position / direction
  error, the largest pull and the largest pull step between points, and the time.
* **Export CSV...** writes, per point, the 3N pulls (`S1T1_pull_mm` ...), the 3N
  tensions (`S1T1_tension_N` ...), the target and the tip (mm), the error and
  `reached` (1 / 0).

### Workspace

**Sampling**: number of samples (10-200000) and a random seed (the same seed gives
the same samples); every motor pull is uniform in +/- the Config-tab pull range.
**Options**: *Color by* (height z, distance from the robot axis, tip angle theta,
largest tendon tension, number of slack tendons) and *Show in the 3D view*.

* **▶ Compute** solves the equilibrium for every sample with the Config-tab
  settings, gravity included, in chunks: the cloud grows in the 3D view while it runs
  and ■ Stop keeps the samples computed so far. About 0.4 ms per sample without
  gravity (3000 samples in ~1 s) and ~4 ms with gravity.
* The result lists the samples, the x / y / z ranges of the tip, the largest distance
  from the axis and tip angle, the share of samples with a slack tendon, the color
  range and the time.
* **Projections** opens the top (x-y) and side (x-z, y-z) views with a color bar.
* **Export CSV...** writes, per sample, the 3N pulls, the tip (mm), theta (deg), the
  largest tension (N) and the number of slack tendons.
* The 3D view draws at most 6000 points (evenly thinned); Projections and the export
  use all of them.

Random pulls of all motors make many tendons slack (about 80 % of the samples at the
default +/-20 mm): the cloud shows every reachable tip position, not only the ones
without slack. Color by *Slack tendons* to see which regions need them.

---

## The model

**Kinematics**: each segment bends with constant curvature. Its bend is the vector
b_i = (bx, by) (angle times the bend direction), so the robot shape is given by six
numbers. Disks are evenly spaced along each segment; the tendons run through their
holes.

**Tendons**: a position-controlled tendon j has the tension

```
T_j = T0 + k (pull_j - r * sum_{i <= owner(j)} d_j . b_i),   clamped to >= T_min
```

(r = hole radius, d_j = its direction): it stretches with the pull and shortens as the
segments it passes through bend toward it. A tension-controlled tendon (follower
mode) holds T0 and its motor pull is the result instead.

**Equilibrium**: the moment balance of each segment,
`(EI / L_i) b_i = r * sum_j d_j T_j + Q_i(b)` (sum over the tendons passing segment i,
Q = gravity moments of the disks and the tip payload). It is solved as the
**minimum of the total potential energy**

```
E(b) = 1/2 b.K.b  -  sum_j Phi_j(r g_j . b)  -  (tension-controlled tendons)  +  V_gravity(b)
```

where Phi_j' = T_j, including the slack branch (so E is smooth also where a tendon goes
slack). Newton's method with a line search on E, the Hessian shifted when gravity
makes it indefinite, and steps of at most 0.3 rad under gravity:

* without gravity E is strictly convex, so the result is the unique solution;
* with gravity the solve always ends in a **stable** equilibrium (the one the robot
  settles into); slack tendons need no separate iteration.

The gravity moments and their derivatives come from central differences of the
potential of all disk centers (batched).

**Sensitivities**: `solve_equilibrium(..., with_sensitivity=True)` also returns
d bends / d pulls (implicit function theorem on the balance: one 6 x 6 solve), used
for exact IK Jacobians.

---

## Inverse kinematics

`core/tendon_ik.inverse_kinematics` finds bounded pulls (within +/- `pull_limit_mm`,
the Config-tab pull range, default 20 mm) near the current ones: bounded least squares
on the tip position error (and, with a target direction, the direction error), plus a
weak pull toward the current pulls (so the solution stays near the current setting and
the pulls are defined).

| Mode | Unknowns | What it does |
|---|---|---|
| **Position** | the 3N motor positions | any pulls; tendons may rise above or drop below T0 |
| **Tension** | the 6 bend components | for each bend, the tensions with the least extra tension: per segment only the two tendons bracketing the needed bend direction rise above T0, the others stay at T0, so no tendon goes slack |
| **Follower** | one driven pull per segment | the other tendons of each segment are servoed to T0; the driven tendons that the tension-mode solution needs are tried first, then the other combinations |

Gravity is included, so the pulls compensate for the sag. Follower mode is soft
(only one tendon per segment is position-controlled): under gravity it reaches fewer
poses, and it rejects poses in which the robot would buckle once the other tendons
are servoed to T0. Use Position or Tension mode there.

**Speed** (default robot, mean over 6 targets, compared with the previous version):

| Gravity | Position | Tension | Follower |
|---|---|---|---|
| none | 250 -> 16 ms | 180 -> 56 ms | 235 -> 107 ms |
| horizontal | 1260 -> 331 ms | 377 -> 208 ms | 3544 -> 1250 ms |
| pointing up | 1395 -> 103 ms | 434 -> 130 ms | 2898 -> 1002 ms |

What changed: exact Jacobians from the equilibrium sensitivities (one solve instead of
one per variable), the `dogbox` least-squares method (the previous `trf` stopped at its
evaluation limit up to ~10 mm of pull away from the optimum), and the energy-based
equilibrium solve (the previous Newton / slack iteration often did not converge with
gravity along the robot axis). Forward kinematics with gravity: 5-25x faster.

---

## Settings file

`data/robot_config.json` holds every Config-tab setting and is written by Apply:

```json
{
  "segment_lengths_mm": [80.0, 80.0, 80.0],
  "tendon_offset_mm": 8.0,
  "disk_radius_mm": 14.0,
  "disks_per_segment": 6,
  "tendon_stiffness_N_per_mm": 5.0,
  "bending_stiffness_Nmm2": 500.0,
  "pretension_N": 5.0,
  "minimum_tension_N": 0.1,
  "tendons_per_segment": 3,
  "segment_angle_offsets_deg": null,
  "gravity_preset": "No gravity",
  "gravity_mps2": [0.0, 0.0, 0.0],
  "disk_mass_g": 2.0,
  "tip_mass_g": 0.0,
  "pull_limit_mm": 20.0
}
```

* Every key is optional (missing = the default above); keys starting with `_` are
  comments and are kept when Apply writes the file.
* `segment_angle_offsets_deg`: `null` = spread evenly, or three angles such as
  `[0, 30, 60]`.
* `gravity_mps2` is in the base frame; `[0, 0, 0]` = no gravity.
* `pull_limit_mm`: motor pull range +/- (mm, above 0, at most 100) for the sliders,
  the IK and the workspace samples.
* You can edit the file by hand and restart. If it is invalid, the simulator shows the
  error and does not start. An older `robot_config.json` in the project folder (from
  before the settings moved to `data/`) is still read.

---

## Using the code without the GUI

Run from the project folder (or put it on `sys.path`). Units: mm, N, deg.

```python
import numpy as np
from core import tendon_model as tm
from core.tendon_ik import inverse_kinematics
from core.robot_config import RobotConfig

tm.set_tendon_layout(3)                       # 3 tendons per segment (before any solve)
lengths, r = [80, 80, 80], 8.0

# forward kinematics: pulls (3, N) in mm
state = tm.forward_kinematics(lengths, r, [[1.5, -0.75, -0.75]] * 3)
print(state.tip_position, state.tip_direction, state.tendon_tensions_N)

# with gravity (robot horizontal, gravity -y) and a 5 g tip payload
gravity = tm.GravityLoad((0, -9.81, 0), disk_mass_g=2.0, tip_mass_g=5.0)
state = tm.forward_kinematics(lengths, r, np.zeros((3, 3)), gravity=gravity)

# inverse kinematics
result = inverse_kinematics(lengths, r, (20, 15, 230), None, np.zeros((3, 3)),
                            match_direction=False, mode="tension", gravity=gravity)
# (pull_limit_mm=... changes the +/-20 mm pull range; config.ik_kwargs() passes it)
print(result.target_reached, result.position_error_mm, result.pulls_mm)

# all settings of a saved configuration
config = RobotConfig()                         # or core.robot_config.load_config()
state = tm.forward_kinematics(config.segment_lengths_mm, config.tendon_offset_mm,
                              np.zeros((3, 3)), **config.model_kwargs())
```

---

## Tests and packing

```
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

* `tests/test_core.py`: straight robot at zero pulls; exact moment balance with slack
  tendons; with gravity (also pointing up and tilted) every solve ends in a stable
  equilibrium; sag direction; sensitivities against finite differences; all IK modes
  reach a target, also with gravity and a direction; the pull range bounds the IK
  solution; follower poses that would buckle are not reported as reached; the solver
  process gives the same result as a direct call; workspace samples are reproducible
  and match the forward kinematics; the settings file (round trip, comments, old
  files, invalid values, pull range).
* `tests/test_gui.py`: builds the window, then checks the shared task flow (buttons
  while a task runs, one task at a time, Stop), a workspace run, and that settings
  take effect only after Apply (which also clears the workspace; a smaller pull
  range clamps the sliders; a change to 4 tendons per segment, and Defaults).
  Skipped without a display; nothing is written to `data/`.

About 10 s. **pack.bat** zips the project for sharing (edit the exclude lists at the
top of `tools/pack.py`); `run.bat` recreates `.venv` on the other computer.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| The window does not open | look at `main.log` in the project folder; delete `.venv` and run `run.bat` again |
| "robot_config.json" error at start | fix the value named in the message in `data/robot_config.json`, or delete the file (defaults) |
| An edit on the Config tab has no effect | press **Apply** (the orange *● not applied* marker shows unapplied edits) |
| "'...' is still running" | only one computation at a time: press ■ Stop or wait |
| Target unreachable | see the causes in the message; try Position or Tension mode, Position only, or a closer target |
| Follower mode does not reach a target under gravity | expected: the other tendons only hold T0; use Position or Tension mode |

---

## Limitations

* Constant curvature per segment; no torsion, no shear, no backbone extension.
* No friction between tendons and disk holes, no tendon routing losses.
* Only gravity and a tip payload as external loads; no contact.
* The tension values (k, EI, T0) are demonstration values, not identified from a real
  robot.
