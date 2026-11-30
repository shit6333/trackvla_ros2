#!/usr/bin/env python3
"""
Close the loop between a simulator client and the ROS pipeline.

Serves the LightNav-0 WebSocket protocol (LightNav-0 docs/PROTOCOL.md: login,
reset, next), so an existing simulator client -- GroupFPV isaac/eval_policy.py
--policy lightnav --server ws://127.0.0.1:<port> -- drives the ROS package as
if it were the model server:

    simulator --(next: JPEG, instruction)--> this bridge
        -> /camera/image_raw -> vla_inference_node -> backend groupnav
           -> LightNav server -> /vla/trajectory + /vla/cot
    simulator <--(actions = trajectory in metres, stop, pointing)-- this bridge

The simulator still integrates the first waypoint with its own base, exactly
as in its evaluation; the ROS executor runs alongside and its /cmd_vel is
logged for comparison but not fed back. Each WebSocket session (one episode;
eval_policy.py reconnects per episode) is one TrackTarget goal with the
episode's instruction. Frames are published in lockstep: one frame, then wait
for the trajectory stamped with it.

Notes:
* The frame is JPEG-decoded here and re-encoded by the backend, a second
  q90 compression the direct evaluation does not have.
* With stop_behavior finish a stop ends the goal; the next frame then starts
  a new goal (and a new server session, so the model's history restarts).
  For tracking use --stop-behavior continue (set on the node per run).

Run inside trackvla-ros2-dev with the pipeline up (scripts/run_groupnav.sh):

    python3 scripts/groupnav_ws_bridge.py --port 8060 --log-dir DIR \
        [--video-dir DIR] [--stop-behavior continue]
"""

import argparse
import base64
import io
import json
import os
import threading
import time

from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from sensor_msgs.msg import Image
from websockets.sync.server import serve

from vla_tracking_interfaces.action import TrackTarget
from vla_tracking_interfaces.msg import VlaCoT, VlaStatus, VlaTrajectory

NS = 1_000_000_000
SCALES = np.array([1.0, 1.0, 1.5])     # config/groupnav.yaml executor scales


def stamp_ns(header):
    return header.stamp.sec * NS + header.stamp.nanosec


def wait_for(cond, timeout, step=0.005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return False


def wait_future(future, timeout):
    return wait_for(future.done, timeout) and future.result()


class Bridge(Node):

    def __init__(self, image_topic):
        super().__init__('groupnav_ws_bridge')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, image_topic, 1)
        self.traj, self.cot, self.debug = {}, {}, {}
        self.state = None
        self.last_cmd = None
        self.create_subscription(VlaTrajectory, 'vla/trajectory',
                                 lambda m: self.traj.__setitem__(stamp_ns(m.header), m), 10)
        self.create_subscription(VlaCoT, 'vla/cot',
                                 lambda m: self.cot.__setitem__(stamp_ns(m.header), m), 10)
        self.create_subscription(Image, 'vla/debug_image',
                                 lambda m: self.debug.__setitem__(stamp_ns(m.header), m), 10)
        self.create_subscription(VlaStatus, 'vla/status',
                                 lambda m: setattr(self, 'state', m.task_state), 10)
        self.create_subscription(Twist, 'cmd_vel',
                                 lambda m: setattr(self, 'last_cmd', m), 10)
        self.action = ActionClient(self, TrackTarget, 'vla/track_target')
        self.node_params = AsyncParameterClient(self, 'vla_inference_node')

    def set_stop_behavior(self, value):
        if not self.node_params.wait_for_services(timeout_sec=5.0):
            raise RuntimeError('vla_inference_node parameter service not found')
        fut = self.node_params.set_parameters([Parameter('stop_behavior', value=value)])
        wait_future(fut, 5.0)

    def start_goal(self, instruction):
        if not self.action.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('no /vla/track_target action server')
        self.state = None
        fut = self.action.send_goal_async(TrackTarget.Goal(instruction=instruction))
        handle = wait_future(fut, 10.0)
        if not handle or not handle.accepted:
            raise RuntimeError('goal rejected')
        result = handle.get_result_async()
        if not wait_for(lambda: self.state == VlaStatus.WARMING_UP, 30.0):
            raise RuntimeError('pipeline never reached WARMING_UP')
        return handle, result

    def step(self, rgb):
        """Publish one frame, return (trajectory, cot, debug image msg)."""
        msg = self.bridge.cv2_to_imgmsg(rgb, 'rgb8')
        msg.header.frame_id = 'camera'
        for _ in range(3):
            msg.header.stamp = self.get_clock().now().to_msg()
            s = stamp_ns(msg.header)
            self.pub.publish(msg)
            if wait_for(lambda: s in self.traj, 4.0):
                wait_for(lambda: s in self.cot, 1.0)
                wait_for(lambda: s in self.debug, 1.0)
                return self.traj.pop(s), self.cot.pop(s, None), self.debug.pop(s, None)
        raise RuntimeError('no trajectory for a frame after 3 attempts')


def reply_from(traj, cot, frame_size):
    wp = np.array([[w.x, w.y, w.theta] for w in traj.waypoints]) * SCALES
    stop = bool(cot.stop) if cot is not None else traj.status == 'stop'
    data = dict(rc=0, actions=dict(step=0, actions=wp[1:].tolist()), stop=stop,
                latency_ms=float(cot.latency_ms) if cot else 0.0,
                raw_text=cot.raw_text if cot else '')
    if not traj.valid:
        data = dict(rc=500, msg=f'invalid trajectory: {traj.status}')
    if cot is not None:
        def ch(p):
            return ([p.u, p.v] if p.has_pixel else None), p.state, p.clamped
        a, o = ch(cot.apos), ch(cot.opos)
        data['pointing'] = dict(mode='ros_bridge', frame_size=[cot.frame_width, cot.frame_height],
                                apos_px=a[0], apos_state=a[1], apos_clamped=a[2],
                                opos_px=o[0], opos_state=o[1], opos_clamped=o[2])
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8060)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--log-dir', required=True)
    ap.add_argument('--video-dir')
    ap.add_argument('--image-topic', default='/camera/image_raw')
    ap.add_argument('--stop-behavior', choices=['finish', 'continue'])
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
    if a.video_dir:
        os.makedirs(a.video_dir, exist_ok=True)

    rclpy.init()
    node = Bridge(a.image_topic)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    if a.stop_behavior:
        node.set_stop_behavior(a.stop_behavior)
        print(f'[bridge] stop_behavior set to {a.stop_behavior}', flush=True)
    counter = {'episode': 0}
    busy = threading.Lock()

    def handle(ws):
        if not busy.acquire(blocking=False):
            ws.close(1013, 'one client at a time')
            return
        try:
            serve_session(ws)
        finally:
            busy.release()

    def serve_session(ws):
        import cv2
        ep = counter['episode']
        counter['episode'] += 1
        goal = result = writer = None
        log = open(f'{a.log_dir}/session_{ep:03d}.jsonl', 'w')
        try:
            for text in ws:
                msg = json.loads(text)
                action, data = msg.get('action'), msg.get('data') or {}
                if action in ('login', 'reset'):
                    ws.send(json.dumps({'action': action, 'data': {'rc': 0}}))
                    continue
                if action != 'next':
                    ws.send(json.dumps({'action': action, 'data': {'rc': 400, 'msg': 'unknown action'}}))
                    continue
                seq = data.get('seq')
                rgb = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(data['image']))).convert('RGB'))
                try:
                    if goal is None or result.done():
                        if goal is not None:
                            log.write(json.dumps(dict(event='goal_restarted', seq=seq)) + '\n')
                        goal, result = node.start_goal(data.get('instruction') or '')
                    t0 = time.time()
                    traj, cot, dbg = node.step(rgb)
                    reply = reply_from(traj, cot, rgb.shape[1::-1])
                except Exception as exc:
                    reply = dict(rc=500, msg=f'{type(exc).__name__}: {exc}')
                    traj = cot = dbg = None
                reply['seq'] = seq
                ws.send(json.dumps({'action': 'next', 'data': reply}))
                cmd = node.last_cmd
                log.write(json.dumps(dict(
                    seq=seq, instruction=data.get('instruction'), rc=reply.get('rc'),
                    wp0=(reply.get('actions') or {}).get('actions', [[None]])[0],
                    stop=reply.get('stop'), raw=reply.get('raw_text'),
                    server_ms=reply.get('latency_ms'), bridge_ms=round((time.time() - t0) * 1000, 1),
                    cmd_vel=[cmd.linear.x, cmd.angular.z] if cmd else None)) + '\n')
                log.flush()
                if a.video_dir and dbg is not None:
                    img = node.bridge.imgmsg_to_cv2(dbg, 'bgr8')
                    if writer is None:
                        writer = cv2.VideoWriter(f'{a.video_dir}/session_{ep:03d}.mp4',
                                                 cv2.VideoWriter_fourcc(*'avc1'), 4.0,
                                                 (img.shape[1], img.shape[0]))
                    writer.write(img)
        finally:
            if writer is not None:
                writer.release()
            if goal is not None and not result.done():
                wait_future(goal.cancel_goal_async(), 5.0)
            log.close()
            print(f'[bridge] session {ep} closed', flush=True)

    with serve(handle, a.host, a.port, max_size=64 * 1024 * 1024) as server:
        print(f'[bridge] serving ws://{a.host}:{a.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    executor.shutdown()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
