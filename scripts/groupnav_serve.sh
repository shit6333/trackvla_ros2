#!/bin/bash
# Start the LightNav-0 server that the groupnav backend talks to.
#
#   scripts/groupnav_serve.sh [export dir]          start (detached) and wait for READY
#   scripts/groupnav_serve.sh stop                  stop it
#
# Environment (defaults in brackets):
#   NAME [groupnav-ros-serve]   container name
#   PORT [8053]                 host port
#   BIND [127.0.0.1]            host address to bind; set the LAN address (not 0.0.0.0 on an
#                               untrusted network: the protocol has no authentication) when the
#                               robot reaches the server over the network
#   GPU_MEM_UTIL [0.12]         vLLM share of the GPU; keep low on a shared GPU
#   MAX_NEW_TOKENS [8]          decode cap: PointCoT answers 2 point + 3 action
#                               tokens + end = 6; a <soc> model needs 12
#   ENV_FILE []                 extra docker --env-file, e.g. LightNav-0
#                               deploy/robot_8gb.env for the 8 GB robot config
#   SRC_MOUNT []                host dir mounted over /app/src (robot_8gb.env
#                               needs the patched LightNav-0 src)
#
# Default checkpoint: the trained PointCoT group-join model
# lightnav_pointcot_mix_v3 step 16000 (GroupFPV test 751 join 68.7).
set -euo pipefail
NAME=${NAME:-groupnav-ros-serve}
if [ "${1:-}" = stop ]; then docker stop "$NAME"; exit 0; fi
CKPT=$(realpath "${1:-/mnt/ext_usb_hdd/y_ricky/groupnav/runs/lightnav_pointcot_mix_v3/export/step_016000}")
PORT=${PORT:-8053}
extra=()
[ -n "${ENV_FILE:-}" ] && extra+=(--env-file "$ENV_FILE")
[ -n "${SRC_MOUNT:-}" ] && extra+=(-v "$(realpath "$SRC_MOUNT")":/app/src:ro)
docker run -d --rm --name "$NAME" --gpus all -p "${BIND:-127.0.0.1}":"$PORT":8050 \
  -v "$CKPT":/models/ckpt:ro "${extra[@]}" \
  -e MODEL_PATH=/models/ckpt -e TASK=vln -e BACKEND=vllm_local \
  -e GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.12}" -e MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8}" lightnav:latest >/dev/null
for _ in $(seq 120); do
  sleep 5
  docker logs "$NAME" 2>&1 | grep -q "\[lightnav-ws\] READY" && { echo "[serve] $CKPT on ws://${BIND:-127.0.0.1}:$PORT"; exit 0; }
  docker ps -q -f name="$NAME" | grep -q . || { echo "server died"; exit 1; }
done
echo "server not ready after 10 min"; exit 1
