# Design decisions

## D001 — Model-independent ROS boundary

The ROS node publishes a normalized trajectory and uses a backend contract.
OmTrackVLA-specific imports and preprocessing stay in an adapter package. This
allows future tracking and approach models to reuse the ROS interfaces and
executor.

## D002 — Configurable waypoint execution count

There is no separate `first_step` versus `follow_until_update` execution mode.
`waypoints_to_execute` controls the maximum number of future points executed from
one prediction and defaults to one. Every newer prediction preempts the remainder
of the old one.

## D003 — Open-loop first implementation

The initial `trajectory_executor_node` converts predicted pose segments to timed
velocity commands without odometry feedback. It therefore does not subscribe to
`/odom`. Closed-loop tracking is deferred and may later add odometry without
changing the trajectory message.

## D004 — Optional Nav2 safety chain

Nav2 Velocity Smoother and Collision Monitor are installed and configured but
disabled by default. Raw experiments must bypass them completely rather than use
no-op thresholds. Basic message validity, timeout, cancellation, and actuator
hard limits remain enabled in all modes.

## D005 — One CUDA-enabled container initially

ROS interfaces, nodes, and the local OmTrackVLA backend share one Ubuntu 24.04,
ROS 2 Jazzy, Python 3.12, CUDA-enabled container. Separate model serving is only
activated if inference dependencies cannot coexist with Jazzy or later deployment
requires process/host isolation.

## D006 — Package first, simulator second

The project first delivers a buildable and tested ROS package/topic pipeline.
Gazebo and physical-robot integrations are separate later phases and do not shape
the first workspace with premature simulator-specific dependencies.

## D007 — No separate bringup/config package initially

Launch files and configuration live in `vla_tracking`. The initial system is too
small to justify a separate `vla_tracking_bringup` or `vla_tracking_config`
package.

## D008 — Local-first Git workflow

Verified work is committed locally to `main`. The repository has no remote and
is not pushed until the project owner creates the online repository and supplies
its URL. Generated artifacts, model caches, checkpoints, credentials, and local
environment files remain untracked.

## D009 — Version pinning anchored to the OmTrackVLA runtime

Dependency versions are taken from the measured `omtrackvla-dev` container
rather than chosen independently, so that a ROS-side numerical difference can be
attributed to the port and not to a silent dependency upgrade. `torch==2.8.0+cu128`
and `torchvision==0.23.0+cu128` match exactly; CUDA 12.8 is also the minimum
build that ships `sm_120` kernels for the target Blackwell GPU.

Two dependencies deviate because Python 3.12 or ROS 2 Jazzy forces it: numpy
tracks the distro `python3-numpy` 1.26.4 that Jazzy's binary extensions link
against, and pip OpenCV is not installed at all because the inference path
imports no `cv2` and `ros-jazzy-cv-bridge` owns image conversion. Both
deviations are recorded in `docs/environment.md`.

## D010 — Inference stack installed into the system interpreter

Ubuntu 24.04 marks the system interpreter as externally managed (PEP 668).
`rclpy` lives there, so the inference stack is installed beside it with
`PIP_BREAK_SYSTEM_PACKAGES=1`. An isolated virtual environment would hide
`rclpy` from torch or torch from `rclpy`, which defeats the single-container
design in D005.

## D011 — Project-owned `Waypoint2D` instead of `geometry_msgs/Pose2D`

The trajectory waypoint type is defined in `vla_tracking_interfaces` as
`float64 x, y, theta`. `geometry_msgs/Pose2D` has identical fields but ROS has
marked it deprecated since Foxy and states it may be removed in any following
release; building the project's foundational interface on it would put both the
message and every recorded bag at risk. `geometry_msgs/Pose` avoids that but
adds a yaw/quaternion conversion on every publish and every execution step, and
a permanently zero `z`, for a model that only predicts planar poses.

Neither alternative provides native RViz rendering: RViz cannot display a
custom `VlaTrajectory` whatever it contains, so visualization requires a
separate `nav_msgs/Path` debug topic under all three options.

## D012 — The backend owns the temporal history

`vla_inference_node` keeps only the most recent frame; the model's temporal
state lives in the backend and is discarded by `reset()`.

OmTrackVLA's history is not imagery. Each frame is encoded once by the frozen
DINOv3 and SigLIP encoders and pooled to a four-token coarse summary; the
history is 31 of those summaries, about 762 KB in total. Having the node hold
31 raw frames and pass a window on every step would force the encoders to run
31 times per step instead of once.

This supersedes the original Phase 3 wording, which placed a bounded temporal
buffer in the node.

## D013 — Warm-up predictions are published but never executed

Until the history is full the backend left-pads it with its earliest frame,
reproducing the upstream evaluator. Such a prediction is returned with
`warming_up` true and `valid` false: it reaches `/vla/trajectory` and RViz for
visibility, and the executor refuses it, so the base is never driven from a
padded history. `Prediction` rejects the contradictory combination of
`warming_up` and `valid` at construction.

At the measured 25.6 Hz the 31-frame history fills in roughly 1.2 s at full
rate, or 3.1 s if frames are sampled at the checkpoint's 10 Hz cadence.

## D014 — The inference node drops frames instead of queueing them

`vla_inference_node` keeps only the newest camera frame and discards any
earlier unconsumed one. Inference is slower than a camera, so a queue would
accumulate lag until the base were driven from imagery that no longer
describes the world. Dropping is the correct behaviour for a control loop.

Taking a frame removes it, so a stalled camera cannot be silently re-inferred
as though it were live, and `max_image_age` rejects frames that are too old.

## D015 — Lateral velocity is passed through by default

The model predicts `[x, y, theta]`, and the upstream evaluator executes all
three against a holonomic simulator agent. The executor therefore publishes
`linear.y` as computed by default (`lateral_policy: preserve`), which is
lossless and matches the behaviour the checkpoint was evaluated under.

`lateral_policy: drop` zeroes it for a base that cannot move sideways, and
logs how much lateral motion was discarded rather than silently swallowing it.

The evaluation configuration settles that this default is the faithful one.
`track_infer_*.yaml` configures agent 1 with `enable_lateral_move: True` and a
`lateral_lin_speed` of its own, so the agent the checkpoint was trained and
scored against could move sideways and the model learned to ask for it.
`drop` therefore discards a degree of freedom the model actively uses; it is
the right setting for a base that cannot move sideways, but it is a loss, not
a neutral simplification.

Folding lateral offset into steering is deliberately not implemented. It would
be a control law, not a conversion, and the first executor is open loop by
D003. Whether a differential-drive base needs that recovery is the one part of
this decision still waiting on a target robot.

## D016 — Staleness is checked two independent ways

`trajectory_timeout` measures time since the executor last accepted a
trajectory and needs no clock agreement with the camera. It is the guard that
stops the base when the upstream dies.

`max_trajectory_age` compares the trajectory's observation stamp with the
executor's clock, and catches the case the timeout cannot see: an upstream
that keeps publishing but is recycling a frozen frame. It defaults to 0.5 s.
An unsynchronised camera clock makes it reject everything, which halts the
robot and logs the measured age, so the failure is safe and diagnosable rather
than silent.

## D017 — Command-chain wiring is computed by one pure function

`vla_tracking.cmd_vel_routing.plan_cmd_vel_chain` decides every topic name in
the optional Nav2 chain, and the launch file consumes its result rather than
scattering conditional remappings through a launch description.

The failure this prevents is specific: if two nodes end up publishing the
final command topic, the base acts on whichever message arrives last and its
behaviour becomes non-deterministic. Concentrating the decision in a pure
function makes the invariant testable exhaustively; all four combinations are
checked in unit tests and were also verified live by counting publishers on
`/cmd_vel`.

The collision monitor is always last in the chain. It must judge the command
that will actually be sent, so smoothing has to happen before it, never after.

## D018 — Nodes stop the base on SIGTERM, not only on SIGINT

`rclpy` installs a SIGINT handler, but SIGTERM ends a Python process outright
without raising `KeyboardInterrupt`, so a `finally` block never runs on that
path. A supervisor, a container stop, or a plain `kill` would therefore have
left the base moving at whatever velocity was last commanded.

Both nodes now install a SIGTERM handler. The executor's commands zero before
exiting, and publishes it more than once with a short gap, because a single
publish issued during teardown can be lost before the middleware sends it.

This is a best-effort guarantee. `SIGKILL` defeats it, so it does not replace
either the executor's own `trajectory_timeout` or a watchdog on the base.

## D019 — Conversion and limiting are separate parameters

Two constants stand between the model and the wheels, and they answer
different questions.

`linear_scale` and its siblings convert a normalized command into metres and
radians per second. They belong to the checkpoint's training environment and
can be derived rather than chosen: EVT-Bench gives agent 1
`longitudinal_lin_speed` 15.0, `lateral_lin_speed` 10.0 and `ang_speed` 6.28,
and `BaseVelNonCylinderAction` integrates over `1 / ctrl_freq` with
`ctrl_freq` 40, so a command of 1.0 covers 15.0 / 40 = 0.375 m in one step;
the labels were integrated with `dt` 0.1, giving 3.75 m/s, 2.5 m/s and
1.57 rad/s per unit. These change when the model changes.

`max_linear_velocity` and its siblings are what a particular robot can
deliver. These change when the platform changes.

The two were originally the same parameter, on the reasoning that the model's
output is bounded to [-1, 1] so scaling by the ceiling is exactly Habitat's
own `clip(v, -1, 1) * speed`. That reasoning does not hold. This checkpoint
sets `use_tanh_actions` false, so the head has no output activation, and the
bound belonged to the simulator, which clipped commands before executing them
rather than teaching the network not to produce them; the labels record the
policy's action before that clip, so even the training targets were not
guaranteed to be inside the range. Measured on out-of-distribution frames the
recovered command reached 4.4.

Conflating them therefore forced any prediction above 1.0 to be cut instead of
scaled, and it also tied a hardware number to a model number: choosing a
slower robot would silently redefine what the model's output meant.

Limiting scales the whole command by a single factor rather than clipping each
axis. The ratio between linear and angular velocity is the turning radius, so
clipping one axis and not another puts the robot on an arc the model never
asked for. Scaling keeps the arc and only slows the traverse; one saturating
axis slowing everything is the right trade for a following task.

Measured in simulation, the recovered command stays between 0.10 and 0.36, so
the limiter does not currently engage at all. This is a correctness and
interface change rather than a fix to something misbehaving today. It will
matter as soon as the model saturates on unfamiliar input, or as soon as a
real platform's ceiling sits below the scales above, which no real base
reaches.

## D020 — A plan holds its last segment instead of expiring

Segment durations come from `dt`, the constant a backend integrated its
waypoints with. That constant says nothing about when a replacement
prediction will arrive, and predictions arrive with jitter because inference
time varies: the measured range is 39 to 55 ms, and that variance lands
directly in the interval between them.

A plan that stopped when its durations ran out therefore commanded a full stop
in the gap before the next prediction landed, on whichever cycles inference had
slowed down. Simulated against the measured jitter at the default rates, one
command in ten was a spurious zero. It failed safe and it stuttered.

It also made `trajectory_timeout` unreachable. With the default
`waypoints_to_execute: 1` a plan was always cleared at `dt` = 0.1 s, long
before the 0.3 s timeout could fire, so a dead upstream stopped the base
through a path that logs nothing. D016 describes that timeout as the guard for
exactly this case, and the guard was dead.

A plan now holds its last segment. Preemption by a newer prediction is the
normal way one ends, and the timeout is the way one ends when the upstream has
died, which is what D016 always claimed. The hold is bounded by that timeout,
so the cost is that a dead upstream leaves the base moving for
`trajectory_timeout` rather than for `dt`: 0.3 s instead of 0.1 s, which at
full speed is `0.3 * max_linear_velocity` metres. Lower the timeout to tighten
it.

This is the behaviour of the visualnav-transformer deployment controller,
which holds a waypoint for a full second while republishing faster than its
model runs, and which has been run on a robot.

`waypoints_to_execute` no longer bounds how long one prediction drives the
base, only how far along it the command keeps changing. Its test was rewritten
to measure the speeds commanded rather than the time spent moving.

## D021 — Against the simulator, `use_sim_time` stays off and the absolute staleness checks are disabled instead

The world pins `real_time_factor` to 1.0 and the nodes keep running on the
wall clock. `sim/config/tracking_sim.yaml` sets `max_image_age` and
`max_trajectory_age` to zero.

The problem `use_sim_time` would solve is real: Gazebo stamps its messages
with simulation time, which starts at zero, so a node on the wall clock reads
every frame as an epoch old and both staleness checks drop everything. The
first attempt at this acceptance run failed exactly that way, with the
pipeline never inferring at all.

Enabling it was measured and rejected. Gazebo publishes `/clock` once per
physics step, and handling that traffic in rclpy is far more expensive than
its volume suggests:

| `/clock` rate | physics step | inference |
| --- | --- | --- |
| 967 Hz | 1 ms | 893 to 1603 ms |
| 250 Hz | 4 ms | 118 to 365 ms |
| off | any | 47 to 64 ms |

At 1 ms the pipeline ran roughly twenty times slower, which then made every
trajectory older than `max_trajectory_age` by the time it was published, so
the executor refused all of them. The whole failure looked like a broken
model and was a clock subscription.

Disabling the two checks loses the ability to notice an upstream that keeps
publishing a frozen frame. It keeps `trajectory_timeout`, which measures time
since the last accepted trajectory, needs no agreement between clocks, and is
the guard that actually stops the robot; that was confirmed to fire in
simulation.

A separate concern remains for running faster than real time. Both nodes mix
clocks, timing plans with `time.monotonic()` while publishing from ROS timers.
Every such use is a difference rather than an absolute, so they agree at a
real-time factor of 1.0 and only there. Faster-than-real-time runs need both
nodes converted to the ROS clock, and would then also need the `/clock` cost
above solved.

## D022 — The simulator lives in its own container

Gazebo Harmonic runs in `trackvla-gazebo:harmonic`, built from
`ros:jazzy-ros-base`, separate from the CUDA inference image.

Both containers use host networking, so they already share a DDS domain and
separation costs nothing at runtime. Sharing would cost a great deal at build
time: the inference image is 33 GB and any Dockerfile change invalidates the
PyTorch layers, so iterating on a world file would mean rebuilding CUDA. It
would also contradict `docs/environment.md`, which excludes simulation from
the inference image.

Gazebo is installed from the ROS apt repository, where
`ros-jazzy-gz-sim-vendor` bundles gz-sim 8.11.0, which is Harmonic. The
`packages.osrfoundation.org` repository is deliberately not added: it would
put a second Gazebo source on the system and invite a version conflict.

## D023 — groupnav is a client of the LightNav-0 server, not an in-process model

`vla_tracking_groupnav` talks to the LightNav-0 WebSocket server
(`lightnav:latest`, TASK=vln, BACKEND=vllm_local) instead of loading the model
in `vla_inference_node`.

The model needs vLLM and the LightNav-0 Python stack, which the
`trackvla-ros2:jazzy-cu128` image does not have; merging the two stacks into
one 33 GB image would make every change a CUDA rebuild (the D022 argument).
The server is also exactly the code the GroupFPV closed-loop evaluation used,
which is what lets the deployed loop be checked step by step against recorded
evaluation episodes (`scripts/groupnav_replay.py`; 2026-11-30: all 5 replayed
episodes stop at the recorded step, 153 of 166 steps give identical tokens).
The server keeps the frame history per session, so `reset()` opens a fresh
connection, as the evaluation client did. The cost is a localhost round trip
of a few milliseconds per step.

## D024 — Per-axis limiting for groupnav

`trajectory_executor_node` gains `limit_mode: per_axis`, which clips v and w
independently. GroupFPV closed-loop evaluation drives
`v = clip(x / DT, v_max)`, `w = clip(yaw / DT, w_max)`; the shape-preserving
default of D019 would execute a different arc whenever one axis saturates, so
the deployed robot would not reproduce the evaluated behaviour. The default
stays `preserve_shape`, so OmTrackVLA is unchanged.

## D025 — A stop prediction ends the goal by default, switchable

`Prediction.stop` marks the model's stop action; the backend returns it as a
valid all-zero trajectory so the executor commands zero. What happens next is
the node's `stop_behavior`: `finish` (default) succeeds the goal, matching the
evaluation, which ends an episode at the first policy stop; `continue` keeps
inferring at zero speed until cancelled, for testing whether the model resumes
when the scene changes.

## D026 — Large frames need a Fast DDS shared-memory profile

Measured 2026-11-30 in `trackvla-ros2-dev`: with the default Fast DDS
configuration a best-effort subscriber in another process received 0 of 10
640x480 rgb8 frames (921 KB) and 10 of 10 at 320x240; a reliable subscriber
received all. The default shared-memory segment is 512 KB, so larger samples
go through fragmented UDP, and best effort drops them. OmTrackVLA had not
shown this because the simulator camera was small. `docker/fastdds_large_frames.xml`
(32 MB segment) fixed it for both QoS settings; `scripts/run_groupnav.sh` sets
it, and every process on the camera topic, the camera driver included, needs
`FASTRTPS_DEFAULT_PROFILES_FILE` pointing at it.
