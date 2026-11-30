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

## 8 GB robot GPU

The bf16 PointCoT checkpoint does not fit: vLLM reports **8.82 GiB for the
weights alone** at load. The original LightNav-0 runs on 8 GB with int8
weight-only quantization (LLM + ViT), reduced history and eager mode
(LightNav-0 `deploy/robot_8gb.env`, 7168 MiB peak, EVT DT SR 84 vs 85 bf16).
The same recipe would have to be applied to the groupnav checkpoint and
re-validated on GroupFPV; no int8 groupnav checkpoint exists yet.
`scripts/groupnav_serve.sh` accepts `ENV_FILE` / `SRC_MOUNT` for that config.

## Later checkpoints

Point `groupnav_serve.sh` at another export dir. A `<soc>` CoT model needs
`MAX_NEW_TOKENS=12`; `/vla/cot` carries apos/opos for any model that emits
them, and `raw_text` for all.
