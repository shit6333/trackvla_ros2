#!/usr/bin/env bash
# Bring up the groupnav pipeline inside the vla_tracking container.
#
#   scripts/run_groupnav.sh [extra launch args, e.g. enable_viz:=true video_path:=/workspace/...mp4]
#
# Needs the LightNav server (scripts/groupnav_serve.sh) and a built workspace.
# GROUPNAV_SERVER_URL overrides ws://127.0.0.1:8053. PARAMS_FILE overrides the parameter file
# (default: the installed config/groupnav.yaml), e.g. a robot's copy of it. Sets the Fast DDS profile
# that lets camera-sized frames reach best-effort subscribers in another
# process (docker/fastdds_large_frames.xml); the camera driver needs it too.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
source install/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$PWD/docker/fastdds_large_frames.xml}
export GROUPNAV_SERVER_URL=${GROUPNAV_SERVER_URL:-ws://127.0.0.1:8053}
PARAMS_FILE=${PARAMS_FILE:-$(ros2 pkg prefix vla_tracking)/share/vla_tracking/config/groupnav.yaml}
exec ros2 launch vla_tracking tracking.launch.py backend:=groupnav params_file:="$PARAMS_FILE" "$@"
