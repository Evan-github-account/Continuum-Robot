# Tendon-Driven continum robot Simulator

Double-click `run_tendon.bat` to launch the simulator UI. The first
run creates a virtual environment and installs the dependencies.

![Simulator: Forward tab with tendon sliders and the 3D view of the three segments](docs/images/screenshot.png)

Double-click `pack.bat` to zip the project to `..\continum_robot_YYYYMMDD_HHMM.zip`
(a new file each time; `.venv`, caches, and logs are left out; edit the lists at
the top of `pack.py` to change what is packed).

The left side follows the CTR-style **Geometry / Forward / Inverse / Trajectory** tab layout;
Forward is selected at startup. The robot has three segments with N tendons each
(3N motors); N is set in `robot_config.json` (see below). Every tendon runs from
its base motor through the disks of all proximal segments and ends at its own
segment, so segment 1 (base) disks have 3N holes, segment 2 has 2N, and segment 3
(tip) has N. Each segment's tendons are 360/N degrees apart. With the default
N = 3 they are 120 degrees apart and the segments are offset by 40 degrees
(S1 0/120/240, S2 40/160/280, S3 80/200/320); with N = 4 they are 90 degrees
apart and offset by 30 degrees (S1 0/90/180/270, S2 30/120/210/300,
S3 60/150/240/330). Tendon sliders range
from -20 to +20 mm. Use the `-` and `+` buttons on either side of a slider for
the configured step size; holding a button repeats the adjustment.

**Holes per segment**: in the Geometry tab, the **Tendon holes** box sets the
tendons (holes) per segment and the segment angle offsets (*Spread segments
evenly* fills them in automatically). Click **Apply all settings**: the sliders,
disk-hole plot and 3D view are rebuilt at once, the pulls reset to their startup
values, any trajectory is cleared, and the choice is saved to `robot_config.json`
so the next start uses it. You can also edit that file in the project folder and
restart the simulator:

```json
{
  "tendons_per_segment": 4,
  "segment_angle_offsets_deg": null
}
```

The same file also stores the Gravity (mounting) settings (`gravity_preset`,
`gravity_mps2`, `disk_mass_g`, `tip_mass_g`; see below).
`tendons_per_segment` is 3 (default) or 4 (up to 6 is accepted). `segment_angle_offsets_deg`
is `null` to spread all holes evenly (360 / (3N) degrees between segments) or three
angles such as `[0, 30, 60]`; offsets that would put two tendons in one hole are
rejected. Keys starting with `_` are comments (kept when the Geometry tab saves). If the file is missing, three
tendons per segment are used; if it is invalid, the simulator shows the error and
does not start.

The plot area has two tabs: **3D view** and **Disk holes**. Disk holes shows each
segment's disk viewed from the tip (+Z toward the viewer, X red, Y green). Holes
are colored by the segment where the tendon ends, and the hole coordinates are
listed below the plot.

The Geometry tab configures segment lengths, hole and disk radii, disk count,
tendon stiffness, backbone bending stiffness (EI), pretension, and minimum
tension. These tension values are editable demonstration parameters. Edit any
Geometry tab values (including gravity) and click **Apply all settings** once to
apply them together. The
forward model uses constant curvature per segment and solves elastic force
balance for all three segments together (fully coupled): pulling a distal
tendon also bends the proximal segments, and bending a proximal segment changes
the path length and tension of every distal tendon routed through it.
Friction is not modeled.

**Gravity (mounting)** in the Geometry tab works as in the concentric tube robot
simulator. *Mounting* is a preset (no gravity, pointing up/down, or horizontal
with gravity along +/-x or +/-y) or *Custom*, and the *Gravity (m/s^2)* x / y / z
fields hold the gravity vector in the base frame (+z = robot axis at the base).
Choosing a preset fills the fields; typing any vector, for example
(0, -6.937, -6.937) for a robot tilted 45 degrees, switches Mounting to Custom
(or to the preset the vector matches). The box also sets the mass per disk
(backbone mass included) and a tip payload. The equilibrium then includes the
gravity moments, the 3D view shows a purple gravity arrow in the gravity
direction, and the readout gives the tip sag compared with no gravity. IK
compensates for gravity. Apply all settings saves the mounting, gravity vector
and masses to `robot_config.json` with the tendon layout, so they are restored
at the next start. Follower mode is soft under gravity (the other tendons of
each segment hold T0), so with horizontal mounting it may not reach a target;
use Position or Tension mode.

The Forward tab has two control modes:

- **Position control**: each slider is a motor position. Moving one tendon does
  not move the other motors, so their tensions change instead.
- **Tension follower**: the moved tendon is the driven tendon; the other motors
  in that segment pay out or take in so they stay at pretension T0, and their
  sliders update automatically. Motors of the other segments hold position.

The inverse-kinematics panel solves for the 3N tendon pulls to reach a target
tip position. **Target** selects *Position only* or *Position + direction*
(theta from +Z, phi azimuth from +X). **IK mode** selects:

- **Position**: all 3N motor positions are free.
- **Tension**: any bend direction; in each segment only the two tendons on either
  side of the needed bend direction rise above pretension T0 and the others stay
  at T0, so no tendon goes slack (with N = 3 this is the slackest tendon at T0).
- **Follower**: one driven tendon per segment with the others at T0 (same as
  the Forward follower mode); fewer poses are reachable than in Tension mode.

The bounded solver stays near the current pull settings where possible. If the
result misses the target by more than 1 mm (or 2 degrees in direction), a
**Target unreachable** message box shows the target, the closest tip reached,
the errors and likely causes (target farther than the robot length, pulls at the
+/-20 mm limit, Follower mode, the direction, or a solver that did not converge);
the sliders keep the closest solution. Jog tip shows the same box. After
solving, the panel lists all 3N final motor pulls and the move from the pulls
before solving (+ = pull in / shorten, - = pay out). **Jog tip** moves the target
one step (mm) from the current tip along a base axis (Forward/Back = +/-X,
Left/Right = +/-Y, Up/Down = +/-Z) and solves IK with the selected mode and target.
Hold a jog button to keep moving (after a short delay, one step per solve); it
stops when the button is released, when the target cannot be reached (the
Target unreachable box), or when the tip stops moving at the workspace edge
(a *Cannot move further* box).

The **Trajectory** tab moves the tip along a Line, Square, Circle or Helix
(optionally keeping the tip direction constant) with the selected IK mode. *Use
current tip* centers the shape on the current tip. Each point is solved in the
background from the previous solution; the 3D view shows the path (dashed) and
the tip trace. Stop, Replay, Clear, a pull/tension/error plot, and a summary
(reached points, RMSE, max pull and pull step) are available. *Export CSV* writes
the 3N motor pulls, tensions, target, tip and error per point.

The 3D view shows the base as a gray square plate at z = 0 and the tip frame as
X/Y/Z axes (red/green/blue). The box above the plot shows the tip
position in the world frame and its tip z-axis direction (theta from +Z, phi
azimuth from +X). The view keeps its scale and camera when tendon
pulls change. Use the mouse
wheel or the Zoom buttons to change scale; drag to rotate, and use Reset view
to restore the initial framing.
