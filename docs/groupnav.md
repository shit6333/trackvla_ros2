# groupnav backend (FPV group joining)

groupnav is a LightNav-0 fine-tune for FPV group joining. Here it runs as a
`vla_tracking` backend: the same action, executor and launch file as
OmTrackVLA. The model itself runs in the LightNav-0 server container; the
backend `vla_tracking_groupnav` is a WebSocket client of it (D023).

```text
camera ─► vla_inference_node ──(ws, JPEG, 4 Hz)──► lightnav server (vLLM, GPU)
              │  backend: groupnav
              ├─► /vla/trajectory ─► trajectory_executor_node ─► /cmd_vel
              ├─► /vla/cot  (apos / opos pixels, raw tokens, stop)
              └─► /vla/status
vla_viz_node: camera + /vla/trajectory + /vla/cot ─► /vla/debug_image, /vla/path
```

## Run

```bash
# 1. Model server (host). Default checkpoint: lightnav_pointcot_mix_v3 step
#    16000, the trained PointCoT group-join model (GroupFPV test 751 join 68.7).
scripts/groupnav_serve.sh [export dir]      # waits for READY; port 8053
scripts/groupnav_serve.sh stop

# 2. Pipeline (in trackvla-ros2-dev). Sets the Fast DDS profile (D026).
docker exec -it trackvla-ros2-dev bash -lc 'scripts/run_groupnav.sh enable_viz:=true'

# 3. Goal
ros2 action send_goal /vla/track_target vla_tracking_interfaces/action/TrackTarget \
    "{instruction: 'Join the group with a woman in a red and black dress and face her.'}" --feedback
```

View `/vla/debug_image` in Foxglove (`scripts/run_foxglove.sh`) or record it
with `video_path:=/workspace/trackvla_ros2/cache/run.mp4`. Every ROS process
on the camera topic needs `FASTRTPS_DEFAULT_PROFILES_FILE=docker/fastdds_large_frames.xml`,
otherwise frames of 640x480 or larger never reach the node (D026).

## What matches the evaluation

`config/groupnav.yaml` reproduces the GroupFPV closed-loop protocol that the
checkpoint was evaluated with (`run.json` of the `groupnav_test_*` runs):

| | GroupFPV eval | ROS |
| --- | --- | --- |
| frame period | DT 0.25 s | `inference_rate: 4.0` |
| frame sent | 640x480, JPEG q90 | `send_width/height: 640/480`, q90 |
| waypoint driven | first row of the chunk | `waypoints_to_execute: 1` |
| command | v = clip(x/DT, 1.0), w = clip(yaw/DT, 1.5) | normalized by 1.0 / 1.5, scales 1.0 / 1.5, `limit_mode: per_axis` (D024) |
| base | two-wheel, lateral ignored | `lateral_policy: drop` |
| stop | episode ends at first policy stop | `stop_behavior: finish` (D025) |

**Replay check** (`scripts/groupnav_replay.py`, 2026-11-30): 5 random GroupFPV
test episodes of `pointcot_mix_v3 s16000`, recorded frames published in
lockstep through the full pipeline. All 5 stop at the same step as the
evaluator recorded; raw tokens identical on 153 of 166 steps; the differing
steps differ by about one apos/opos grid cell or a fine action-code token
(mean first-waypoint difference ≤ 4 mm), consistent with re-encoding the saved
q90 JPEGs. Two runs gave identical numbers. Server latency median 157 ms /
p95 199 ms with the GPU shared with training (89–98 % utilisation).

## Does the ROS package change the model's output? No (2026-11-30)

Same frames into both paths, outputs compared step by step:

| check | frames | result |
| --- | --- | --- |
| GroupFPV join replay (`groupnav_replay.py`) | 25 recorded test episodes, 700 steps | stop at the recorded step 25/25; raw tokens equal 636/700 (90.9 %); first waypoint mean diff 1–2 mm |
| Isaac tracking replay (`groupnav_replay.py --continue`) | 9 recorded direct-run episodes, 1080 steps | raw tokens equal 994/1080 (92.0 %), stop flag 1073/1080, first waypoint mean diff ≈ 1 mm |
| attribution (`groupnav_reencode_check.py`): same frames re-encoded at q90, no ROS | the same 1080 steps | equal to the ROS replay **1080/1080 (100 %)**, to the direct run 994/1080 |
| executor | 1080 closed-loop steps | `/cmd_vel` = clip(x/DT, 1.0), clip(yaw/DT, 1.5) on every step that had a fresh trajectory; the rest were the 0.6 s timeout stopping the base while Isaac rendered |

So the replay differences (≈ 8 %) come only from compressing an already
compressed recorded JPEG a second time. On a robot the camera frame is raw
and the backend compresses it once, as the evaluation did.

## Closed loop in Isaac (tracking)

`scripts/groupnav_ws_bridge.py` serves the LightNav protocol to GroupFPV
`isaac/eval_policy.py`, so Isaac → ROS package → model → ROS → Isaac runs in
lockstep (`scripts/groupnav_isaac_track.sh`, scored by
`scripts/groupnav_track_score.py` with the EVT rules of
`groupnav/isaac_track/make_track.py`; the scorer reproduces the expert QC 9/9).
Tracking runs with `stop_behavior: continue` (set per goal, e.g.
`--stop-behavior continue` on the bridge).

9 `groupfpv_track_v1` episodes (3 DT / 3 STT / 3 AT; Isaac tracking was not in
this checkpoint's training data), PointCoT mix_v3 s16000:

| run | SR | TR | CR | Lost |
| --- | --- | --- | --- | --- |
| ROS (bridge) | 1/9 | 70.8 % | 2/9 | 6/9 |
| direct to the server, run 1 | 4/9 | 77.4 % | 1/9 | 3/9 |
| direct to the server, run 2 | 1/9 | 73.7 % | 4/9 | 2/9 |

Isaac rendering is not deterministic across runs (frame 0 differs by a mean
of ~1 grey level, up to 11 in a scene compiling shaders), the action tokens
react to it, and closed-loop rollouts diverge from step 0–5. The two direct
runs alone span 1/9–4/9, so these closed-loop numbers cannot compare paths;
the replay checks above do. Failure modes seen in the videos (all 9 watched):
target lost behind walls / partitions, target turning back toward the robot
(the replayed people do not avoid this robot, so some collisions are replay
artefacts), AT clones taking over, and repeated stop tokens when a person is
close in front (a join-training prior).

## Not the same as the evaluation

- **Camera.** Training cameras vary per episode (hfov ~90–128°, height
  ~0.8–1.4 m, pitch 0–5° up, 640x480). A robot camera outside that range is
  an untested input.
- **Timing.** Evaluation is lockstep: the world waits for the model. On a
  robot the model sees a frame every 0.25 s while the base keeps moving during
  the ~0.15–0.2 s of inference; and a frame older than `max_image_age` is
  skipped, which changes the frame sequence the server's history holds.
- **Speeds.** `max_*_velocity` 1.0 / 1.5 are the evaluation clip values, not
  the robot's; set them from the real base.

## Deploying on a robot

Not yet run on hardware. Follow [deployment.md](deployment.md) for the generic parts:
- install and the image;
- what the robot must provide: an RGB camera with `header.stamp`, and a base on `/cmd_vel`;
- safety: a hardware e-stop, and `twist_mux` with a joystick above the pipeline.

The groupnav-specific steps are below.

**1. Where the model runs.** Pick one layout:

| layout | GPU needed | what crosses the network |
| --- | --- | --- |
| server on the robot | about 10 GB in bf16, so an 8 GB card needs int8 (next section) | nothing |
| server on a workstation, ROS on the robot | none on the robot; the ROS side needs no CUDA | one JPEG per step at 4 Hz, a few tens of kB, over WebSocket; ROS/DDS stays on the robot |

- **Workstation layout:**
  - start the server with `BIND=<workstation LAN IP> scripts/groupnav_serve.sh`;
  - on the robot, set `server_url: ws://<that IP>:8053`;
  - use a trusted network only, because the protocol has no authentication;
  - the round trip adds to the step time, so measure it (`/vla/status` `last_inference_duration`).

**2. Parameter file.** Copy `config/groupnav.yaml` to `groupnav_<robot>.yaml` and change only these:

| parameter | set it to |
| --- | --- |
| `image_topic` (all three nodes) | the camera topic |
| `server_url` | the server, if not `ws://127.0.0.1:8053` |
| `send_width` / `send_height` | 640 / 480 as in GroupFPV; with a non-4:3 camera, see the camera note below |
| `max_linear_velocity` / `max_angular_velocity` | start at 0.3 m/s / 1.0 rad/s, then the base's real limits (eval used 1.0 / 1.5) |
| `lateral_policy` | `drop` for a differential-drive base (default) |
| `stop_behavior` | `finish` for join (default); `continue` for tracking-style use |
| `hfov_deg`, `camera_height`, `camera_pitch_deg` (viz), or `camera_info_topic` | the robot camera, only for the debug overlay |

Leave `linear_scale` / `angular_scale` (1.0 / 1.5), `limit_mode: per_axis`,
`inference_rate: 4.0` and `waypoints_to_execute: 1` as they are. They
reproduce the evaluated loop.

**3. Camera.**
- The model's join behaviour was trained on a randomized GroupFPV camera: hfov 90–130° (median 110), height 0.8–1.5 m (median 1.18), pitch 0–9° up, 640×480. Mount the robot camera inside that range.
- The tracking data used a fixed 384², 90°, 0.86 m camera. See `ProjectDocs/proposals/camera_gap_groupfpv_vs_evt_20261130.md`.
- Frames are resized to 448×256 without keeping the aspect ratio, so a 16:9 camera arrives with a different stretch than training. Prefer 4:3.
- Set `FASTRTPS_DEFAULT_PROFILES_FILE=docker/fastdds_large_frames.xml` for the camera driver too (D026).

**4. Launch** (inside the container):

```bash
PARAMS_FILE=/workspace/trackvla_ros2/src/vla_tracking/config/groupnav_<robot>.yaml \
GROUPNAV_SERVER_URL=ws://<server>:8053 \
scripts/run_groupnav.sh enable_viz:=true enable_velocity_smoother:=true
ros2 action send_goal /vla/track_target vla_tracking_interfaces/action/TrackTarget \
    "{instruction: 'Join the group with a woman in a red dress and face her.'}" --feedback
```

Watch `/vla/debug_image` in Foxglove (`scripts/run_foxglove.sh`). With
`stop_behavior: finish`, the goal ends as succeeded when the model stops.

**maica robots** (ZBOX, RTX 4070 laptop 8 GB, base on `/rover_twist`): use
`config/groupnav_maica.yaml` (or `tracking_maica.yaml` for OmTrackVLA) and add
`enable_velocity_smoother:=true cmd_vel_topic:=/rover_twist` to drive the base.
Without `cmd_vel_topic` the chain publishes `/cmd_vel`, which nothing on maica
listens to, so that is the dry run. `image_topic:=` is optional; empty uses the
params file.

**5. Bring-up order** (as in deployment.md):
1. wheels up, `backend:=fake`;
2. wheels up, `backend:=groupnav`, and check that `/cmd_vel` and the overlay make sense;
3. on the floor at 0.3 m/s with one group in view;
4. raise the limits.

## 8 GB robot GPU (int8, 2026-11-30)

- **bf16 does not fit.** vLLM reports 8.82 GiB for the weights alone.
- **int8 checkpoint:** `/mnt/ext_usb_hdd/y_ricky/groupnav_ros/ckpt/pointcot_mix_v3_s16000_w8a16_vit` (4.6 GB).
  - Made with LightNav-0's robot recipe: `refertrack_storage/logs/vram/quantize_lightnav_w8a16.py SRC DST --include-visual`.
  - That is weight-only int8 for all 356 Linear layers of the LLM and the ViT; the worst per-layer relative error is 0.026.
  - `eval_config.json` is unchanged, so the full 64-frame history is kept. LightNav-0's own robot config shortens it; we did not.
- **Server config:** `docker/groupnav_robot_8gb.env`, which needs the LightNav-0 `src` patch `docker/lightnav0_vllm_utils.patch` (`git apply` it in LightNav-0, or use the bundle below). `GPU_MEM_UTIL` stays at the script default 0.12, as validated; the KV pool size is set by `VLN_KV_CACHE_GIB` (LightNav-0's own 8 GB config uses 0.25 the same way):

```bash
ENV_FILE=docker/groupnav_robot_8gb.env SRC_MOUNT=<LightNav-0>/src \
  scripts/groupnav_serve.sh /path/to/pointcot_mix_v3_s16000_w8a16_vit
```

**Measured on the workstation** (process VRAM by nvidia-smi every 0.5 s, 9 Isaac tracking episodes of 120 steps each, so the history window fills):

| config | startup | peak |
| --- | --- | --- |
| int8 + eager + KV 0.37 GiB (max_model_len 2560) | 6558 MiB | 7956 MiB |
| + ViT cache on CPU (`VLN_VIT_CACHE_CPU=1`) | 6558 MiB | 7956 MiB, so this is not the cause |
| **+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (chosen)** | 6508 MiB | **6748 MiB** |

The last two options leave the output byte-identical: 1080/1080 and 1780/1780 steps.

**int8 vs bf16 on identical inputs** (`scripts/groupnav_reencode_check.py --url <int8 server>`; frames re-encoded on both sides):

| set | tokens equal | stop flag equal | first stop at the same step | first-waypoint diff (mean) |
| --- | --- | --- | --- | --- |
| GroupFPV join, 25 test episodes, 700 steps | 600 (85.7 %) | 699 (99.9 %) | 24/25 | 3 mm, 0.003 rad |
| Isaac tracking, 9 episodes, 1080 steps | 940 (87.0 %) | 1073 (99.4 %) | 6/9 (the others differ by 1–2 steps) | 2 mm, 0.003 rad |

- **The one join miss:** in `e1_test_os_0080_020`, bf16 stops at the last recorded step and int8 does not. Open-loop replay cannot show the next step.
- **Server latency:** median 133–163 ms on the shared workstation GPU, about the same as bf16.
**Closed-loop GroupFPV join, int8 vs bf16** (vla session, 2026-12-01; 107 temp_val200
episodes, every other scene list, paired with bf16 run `tv200_pointcot_mixv3_s16000`;
dt 0.25, horizon 30, v_max 1.0; the int8 server above, batch 1). Preliminary, not a
test-751 number; with n = 107 a paired difference of about ±8 points is not ruled out.

| metric | int8 | bf16 | only int8 / only bf16 | exact McNemar p |
| --- | --- | --- | --- | --- |
| join | 60.7 | 61.7 | 6 / 7 | 1.0 |
| join w/o occlusion | 81.3 | 79.4 | 7 / 5 | 0.77 |
| wrong | 7.5 | 4.7 | 4 / 1 | 0.38 |
| collide | 15.0 | 8.4 | 13 / 6 | 0.17 |

- near 83.2 / 84.1, occluded 29.0 / 28.0, pspace 36.4 / 36.4, ospace_path 0.9 / 0.0.
- **Collide:** the extra collisions are mostly `target_contact` (centre < 0.6 m to a
  target member; 10 vs 2 episodes, closest 0.45–0.60 m). Wall and walker hits did not
  rise. On the robot it may stop a little close to group members: watch for it, and
  keep a collision monitor between the pipeline and the base.
- **Latency:** int8 server median 146 ms, p95 188 ms per step (workstation GPU).
- Results: `groupnav/eval/results_v2/tv200sub107_int8_pointcot_mixv3_s16000.json`.

**Long sessions: the ViT cache must live on the CPU** (2026-12-01). On the robot (maica,
RTX 4070 laptop GPU, 7.59 GiB usable) the server ran out of memory after about 2 min of one
continuous task. Cause: the checkpoint's SlowFast history makes LightNav keep up to 512 ViT
tubelet embeddings on the GPU, and a session longer than the 30 s episodes measured above
fills them. One 900-step session on the workstation, server process VRAM:

| ViT cache | start | end of 900 steps | median latency |
| --- | --- | --- | --- |
| GPU, 512 entries (LightNav default here) | 6508 MiB | 8890 MiB, still rising | 145–217 ms |
| GPU, 128 entries (`VLN_VIT_CACHE_ENTRIES=128`) | 6508 MiB | 7716 MiB, flat | 178–245 ms |
| **CPU (`VLN_VIT_CACHE_CPU=1`, now in `groupnav_robot_8gb.env`)** | 6508 MiB | **6570 MiB, flat** | 180–234 ms |

The cache only saves ViT work (a hit returns the same tensor as a fresh forward), so the
outputs do not change. Probe: `cache/groupnav_int8/vram_long_20261201/` (not committed).

**On the robot so far:** about 120 ms per step at 640×480 (maica, 2026-12-01).

### Shipping the int8 server to the robot

- **Bundle** (workstation): `/mnt/ext_usb_hdd/y_ricky/groupnav_ros/release_20261201/groupnav_int8_robot_20261201.tar` (+ `.sha256`).
  It holds `pointcot_mix_v3_s16000_w8a16_vit/` (the checkpoint) and `lightnav0_src/`, the exact
  LightNav-0 `src` the int8 server was validated with (upstream commit in `SOURCE.txt`, plus
  `docker/lightnav0_vllm_utils.patch`).
- **Image:** `lightnav:latest` is LightNav-0's own `Dockerfile` (x86-64, NVIDIA driver with CUDA 12.8 support).
  Build it on the robot from the commit in `SOURCE.txt`, or `docker save lightnav:latest | gzip`
  on the workstation (17 GB unpacked) and `docker load` it there.

```bash
# on the robot
sha256sum -c groupnav_int8_robot_20261201.tar.sha256
mkdir -p ~/groupnav && tar -xf groupnav_int8_robot_20261201.tar -C ~/groupnav
git clone https://github.com/lightorigins/LightNav-0.git && cd LightNav-0 \
  && git checkout <commit from SOURCE.txt> && docker build -t lightnav:latest . && cd ..
cd trackvla_ros2
ENV_FILE=docker/groupnav_robot_8gb.env SRC_MOUNT=~/groupnav/lightnav0_src \
  scripts/groupnav_serve.sh ~/groupnav/pointcot_mix_v3_s16000_w8a16_vit
```

## Later checkpoints

Point `groupnav_serve.sh` at another export dir. A `<soc>` CoT model needs
`MAX_NEW_TOKENS=12`; `/vla/cot` carries apos/opos for any model that emits
them, and `raw_text` for all.
