#!/bin/bash
# Closed-loop tracking in Isaac Sim through the ROS package (via groupnav_ws_bridge.py).
#
#   scripts/groupnav_isaac_track.sh <run name> <list dir> [horizon s, default 30]
#
# Needs: LightNav server (groupnav_serve.sh), pipeline (run_groupnav.sh enable_viz:=true) and
# bridge (groupnav_ws_bridge.py --port 8060 --stop-behavior continue) in trackvla-ros2-dev, and a
# running isaacsim-eval. Each <list dir>/*.txt holds one episode id of groupfpv_track_v1; before
# each episode the viz node gets that episode's camera. GroupFPV isaac/eval_policy.py runs with
# --no-stop (tracking has no end-of-task stop) into /data/groupfpv_eval/<run name>/.
set -uo pipefail
RUN=$1; LISTS=$2; HORIZON=${3:-30}
G=/workspace/referTrack/data/datasets/GroupFPV_Dataset
EPS=/mnt/ext_usb_hdd/y_ricky/groupfpv_track_v1/episodes
for f in "$LISTS"/*.txt; do
  e=$(head -1 "$f")
  read -r hfov ch pitch < <(python3 -c "import json;r=json.load(open('$EPS/$e.json'))['robot'];print(r['hfov_deg'],r['camera_height'],r['pitch_deg'])")
  docker exec trackvla-ros2-dev bash -lc "source /opt/ros/jazzy/setup.bash && source /workspace/trackvla_ros2/install/setup.bash && \
    ros2 param set /vla_viz_node hfov_deg $hfov >/dev/null && ros2 param set /vla_viz_node camera_height $ch >/dev/null && \
    ros2 param set /vla_viz_node camera_pitch_deg $pitch >/dev/null"
  echo "[$e] camera hfov $hfov h $ch pitch $pitch"
  for attempt in 1 2 3; do
    docker exec -w /isaac-sim isaacsim-eval ./python.sh "$G/isaac/eval_policy.py" --policy lightnav \
      --run "$RUN" --list "/data/groupnav_ros/$(basename "$LISTS")/$e.txt" --episodes-dir /data/groupfpv_track_v1/episodes \
      --server ws://127.0.0.1:8060 --no-stop --horizon "$HORIZON" 2>&1 | grep -aE "^(RESULT|DONE)|\[lightnav\] rc|Traceback|Error" || true
    [ -f "/mnt/ext_usb_hdd/y_ricky/groupfpv_eval/$RUN/$e/meta.json" ] && break
    echo "[$e] retry $attempt"
  done
done
echo "[done] /mnt/ext_usb_hdd/y_ricky/groupfpv_eval/$RUN"
