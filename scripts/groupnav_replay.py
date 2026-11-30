#!/usr/bin/env python3
"""
Replay recorded GroupFPV closed-loop episodes through the ROS pipeline.

For every episode directory (rgb/0000.jpg..., steps.jsonl, meta.json written by
GroupFPV isaac/eval_policy.py), this sends a TrackTarget goal with the
episode's instruction and publishes the recorded frames on the camera topic in
lockstep: frame k is published, then the script waits for the /vla/trajectory
(and /vla/cot) stamped with that frame before publishing k+1. The model
therefore sees exactly the frame sequence it saw during evaluation, so the
ROS outputs can be compared step by step with what the evaluator recorded:

* raw tokens (/vla/cot raw_text vs steps.jsonl raw),
* first waypoint in metres (trajectory * scales vs steps.jsonl waypoint),
* the step of the first stop.

Expected differences: the recorded frames were saved as JPEG q90 and are
re-encoded at q90 here, so pixels differ slightly from the rendered frames the
evaluator sent; vLLM batching can also change low-order bits.

Run inside trackvla-ros2-dev with the pipeline up (backend:=groupnav):

    python3 scripts/groupnav_replay.py cache/groupnav_replay/<run>/* \
        --out cache/groupnav_replay/report.json [--video-dir DIR]

With --video-dir, /vla/debug_image of every episode is written as an mp4, and
the viz node's camera parameters are set from each episode's meta.json.
"""

import argparse
import glob
import json
import os
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from sensor_msgs.msg import Image

from vla_tracking_interfaces.action import TrackTarget
from vla_tracking_interfaces.msg import VlaCoT, VlaStatus, VlaTrajectory

NS = 1_000_000_000
SCALES = np.array([1.0, 1.0, 1.5])     # config/groupnav.yaml executor scales


def stamp_ns(header):
    return header.stamp.sec * NS + header.stamp.nanosec


class Replay(Node):

    def __init__(self, image_topic):
        super().__init__('groupnav_replay')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, image_topic, 1)
        self.traj, self.cot, self.debug = {}, {}, {}
        self.state = None
        self.create_subscription(VlaTrajectory, 'vla/trajectory',
                                 lambda m: self.traj.__setitem__(stamp_ns(m.header), m), 10)
        self.create_subscription(VlaCoT, 'vla/cot',
                                 lambda m: self.cot.__setitem__(stamp_ns(m.header), m), 10)
        self.create_subscription(Image, 'vla/debug_image',
                                 lambda m: self.debug.__setitem__(stamp_ns(m.header), m), 10)
        self.create_subscription(VlaStatus, 'vla/status',
                                 lambda m: setattr(self, 'state', m.task_state), 10)
        self.action = ActionClient(self, TrackTarget, 'vla/track_target')
        self.viz_params = AsyncParameterClient(self, 'vla_viz_node')

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def wait(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
            if cond():
                return True
        return False

    def run_episode(self, ep_dir, video_dir, want_debug, keep_going=False):
        meta = json.load(open(f'{ep_dir}/meta.json'))
        steps = [json.loads(line) for line in open(f'{ep_dir}/steps.jsonl')]
        frames = sorted(glob.glob(f'{ep_dir}/rgb/*.jpg'))
        name = os.path.basename(ep_dir.rstrip('/'))

        if want_debug and self.viz_params.wait_for_services(timeout_sec=2.0):
            fut = self.viz_params.set_parameters([
                Parameter('hfov_deg', value=float(meta['hfov_deg'])),
                Parameter('camera_height', value=float(meta['camera_height'])),
                Parameter('camera_pitch_deg', value=float(meta['pitch_deg'])),
            ])
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)

        if not self.action.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('no /vla/track_target action server')
        self.state = None
        goal_future = self.action.send_goal_async(
            TrackTarget.Goal(instruction=meta['instruction']))
        rclpy.spin_until_future_complete(self, goal_future, timeout_sec=10.0)
        handle = goal_future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError('goal rejected')
        result_future = handle.get_result_async()
        # The node clears its frame buffer after the backend reset; a frame
        # published before that would be lost.
        if not self.wait(lambda: self.state == VlaStatus.WARMING_UP, 30.0):
            raise RuntimeError('pipeline never reached WARMING_UP')

        rows, writer = [], None
        for k, path in enumerate(frames):
            if k >= len(steps) or 'waypoint' not in steps[k]:
                break                                   # last recorded row has no action
            if result_future.done():
                break
            rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            msg = self.bridge.cv2_to_imgmsg(rgb, 'rgb8')
            msg.header.frame_id = 'camera'
            got = False
            for _ in range(3):
                # Republish if the loop missed it (e.g. skipped as too old
                # after a latency spike), with a fresh stamp each time.
                msg.header.stamp = self.get_clock().now().to_msg()
                s = stamp_ns(msg.header)
                self.pub.publish(msg)
                if self.wait(lambda: s in self.traj, 4.0):
                    got = True
                    break
            if not got:
                raise RuntimeError(f'{name}: no trajectory for frame {k}')
            self.wait(lambda: s in self.cot, 1.0)
            traj, cot, ref = self.traj.pop(s), self.cot.pop(s, None), steps[k]
            wp = (np.array([[w.x, w.y, w.theta] for w in traj.waypoints]) * SCALES)
            first = wp[1].tolist() if len(wp) > 1 else [0.0, 0.0, 0.0]
            rows.append(dict(
                k=k,
                raw=cot.raw_text if cot else None, raw_ref=ref.get('raw'),
                wp=first, wp_ref=ref['waypoint'],
                stop=bool(cot.stop) if cot else traj.status == 'stop',
                stop_ref=bool(ref.get('stop')),
                server_ms=cot.latency_ms if cot else None,
                apos=[cot.apos.u, cot.apos.v] if cot and cot.apos.has_pixel else None,
            ))
            if want_debug:
                self.wait(lambda: s in self.debug, 1.0)
                dbg = self.debug.pop(s, None)
                if dbg is not None:
                    img = self.bridge.imgmsg_to_cv2(dbg, 'bgr8')
                    if writer is None:
                        h, w = img.shape[:2]
                        writer = cv2.VideoWriter(f'{video_dir}/{name}.mp4',
                                                 cv2.VideoWriter_fourcc(*'mp4v'), 4.0, (w, h))
                    writer.write(img)
            if rows[-1]['stop'] and not keep_going:
                break
        if writer is not None:
            writer.release()

        if not result_future.done():
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=5.0)
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=10.0)
        res = result_future.result()
        return dict(episode=name, instruction=meta['instruction'], steps=rows,
                    goal_status=int(res.status) if res else None,
                    goal_message=res.result.message if res else None,
                    ref_stop_step=next((r['k'] for r in steps if r.get('stop')), None))


def summarize(ep):
    rows = ep['steps']
    n = len(rows)
    raw_eq = sum(r['raw'] == r['raw_ref'] for r in rows)
    d = np.array([np.abs(np.array(r['wp']) - np.array(r['wp_ref'])) for r in rows]) if rows else np.zeros((0, 3))
    stop_step = next((r['k'] for r in rows if r['stop']), None)
    return dict(episode=ep['episode'], steps=n, raw_equal=raw_eq,
                wp_absdiff_max=d.max(axis=0).round(4).tolist() if n else None,
                wp_absdiff_mean=d.mean(axis=0).round(4).tolist() if n else None,
                stop_step=stop_step, ref_stop_step=ep['ref_stop_step'],
                goal_message=ep['goal_message'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('episodes', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--video-dir')
    ap.add_argument('--image-topic', default='/camera/image_raw')
    ap.add_argument('--continue', dest='keep_going', action='store_true',
                    help='do not end at a stop prediction (tracking runs with --no-stop); '
                         'the node must run with stop_behavior continue')
    a = ap.parse_args()
    if a.video_dir:
        os.makedirs(a.video_dir, exist_ok=True)
    rclpy.init()
    node = Replay(a.image_topic)
    node.spin_for(1.0)
    results = []
    for ep in a.episodes:
        r = node.run_episode(ep, a.video_dir, bool(a.video_dir), a.keep_going)
        results.append(r)
        print(json.dumps(summarize(r)), flush=True)
        node.spin_for(1.0)
    json.dump(dict(summary=[summarize(r) for r in results], episodes=results),
              open(a.out, 'w'), indent=1)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
