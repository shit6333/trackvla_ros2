"""
Debug visualization: camera frame + predicted trajectory + CoT points.

Subscribes to the camera, /vla/trajectory, /vla/cot and /vla/status, pairs
them by observation stamp (the trajectory and the CoT of one step carry the
stamp of the frame they were computed from), and publishes

* /vla/debug_image (sensor_msgs/Image, bgr8): the frame the model saw, with
  the trajectory drawn on it (trajectory_overlay: anchored at the bottom
  edge by default, or the true floor projection), the action-target point (apos) and
  the attended-object point (opos), the raw model tokens and the command;
* /vla/path (nav_msgs/Path): the same trajectory in metres in base_link, for
  RViz.

Optionally writes the debug frames to an mp4 (video_path).

Floor projection is a pinhole camera at camera_height above the floor,
pitched by camera_pitch_deg (positive looks up, the GroupFPV convention,
isaac/eval_policy.py l.471), camera_forward_offset ahead of base_link. The
intrinsics come from camera_info_topic when it is set and publishing,
otherwise from hfov_deg with square pixels and a centred principal point
[our choice]. Waypoints are normalized in the message; this node turns them
back into metres with the same linear/lateral/angular scales as the executor.
"""

from collections import OrderedDict
import math
import threading
from typing import Optional

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from vla_tracking.image_crop import crop_box
from vla_tracking_interfaces.msg import VlaCoT, VlaStatus, VlaTrajectory

NANOSECONDS_PER_SECOND = 1_000_000_000
CACHE_SIZE = 40

TRAJ_COLOR = (255, 220, 0)       # BGR cyan-ish
FIRST_COLOR = (0, 230, 255)      # yellow: the waypoint that is executed
APOS_COLOR = (60, 220, 60)       # green
OPOS_COLOR = (230, 60, 230)      # magenta
STOP_COLOR = (40, 40, 230)       # red


def _stamp_ns(header) -> int:
    return header.stamp.sec * NANOSECONDS_PER_SECOND + header.stamp.nanosec


class _Cache:
    """A small stamp-keyed cache that forgets the oldest entries."""

    def __init__(self, size=CACHE_SIZE):
        self._items = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def put(self, key, value):
        with self._lock:
            self._items[key] = value
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def get(self, key):
        with self._lock:
            return self._items.get(key)


def project_floor(points_xy, width, height, intrinsics, camera_height,
                  pitch_deg, forward_offset):
    """
    Project base_link floor points (x forward, y left, metres) to pixels.

    Returns an (N, 2) float array, with NaN rows for points that are behind
    the camera or too close to its horizon to draw.
    """
    fx, fy, cx, cy = intrinsics
    pitch = math.radians(pitch_deg)
    forward = np.array([math.cos(pitch), 0.0, math.sin(pitch)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.array([math.sin(pitch), 0.0, -math.cos(pitch)])
    out = np.full((len(points_xy), 2), np.nan)
    for i, (x, y) in enumerate(points_xy):
        d = np.array([x - forward_offset, y, -camera_height])
        zc = float(d @ forward)
        if zc < 0.05:
            continue
        out[i, 0] = cx + fx * float(d @ right) / zc
        out[i, 1] = cy + fy * float(d @ down) / zc
    return out


def bottom_edge_distance(intrinsics, height, camera_height, pitch_deg):
    """
    Distance ahead of the camera where the floor meets the image bottom edge.

    Returns None when the bottom edge never reaches the floor (camera pitched
    up by more than half its vertical field of view).
    """
    fx, fy, cx, cy = intrinsics
    below_axis = math.atan2(height - cy, fy)
    depression = below_axis - math.radians(pitch_deg)
    if depression <= 1e-3:
        return None
    return camera_height / math.tan(depression)


def cumulative_metric(trajectory, scales):
    """Waypoints of a VlaTrajectory in metres / radians (cumulative poses)."""
    s = np.asarray(scales, dtype=np.float64)
    return np.array(
        [[w.x, w.y, w.theta] for w in trajectory.waypoints],
        dtype=np.float64,
    ).reshape(-1, 3) * s


class VlaVizNode(Node):
    """Renders the model's view of one step onto the camera frame."""

    def __init__(self, **kwargs):
        super().__init__('vla_viz_node', **kwargs)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '')
        self.declare_parameter('hfov_deg', 90.0)
        self.declare_parameter('camera_height', 1.2)
        self.declare_parameter('camera_pitch_deg', 0.0)
        self.declare_parameter('camera_forward_offset', 0.0)
        # Same meaning and values as the executor's; see config/*.yaml.
        self.declare_parameter('linear_scale', 1.0)
        self.declare_parameter('lateral_scale', 1.0)
        self.declare_parameter('angular_scale', 1.0)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('video_path', '')
        self.declare_parameter('video_fps', 4.0)
        # anchored  - the path starts at the bottom centre of the frame: the
        #             floor projection shifted forward so that the robot stands
        #             where the floor meets the bottom edge. Always visible;
        #             direction and curvature are right, distances are not
        #             (everything is pushed out by that bottom-edge distance).
        # projected - true floor projection; the near waypoints fall below the
        #             frame unless the camera looks down.
        self.declare_parameter('trajectory_overlay', 'anchored')
        # The 3 m top-down view in the bottom-right corner.
        self.declare_parameter('show_top_down_inset', False)
        # Size of the published debug image. Both set: exactly that size,
        # 640x480 by default, which is what the model is sent (send_width /
        # send_height), so a 16:9 camera is shown squeezed the way the model
        # sees it. Height 0 keeps the aspect ratio; width 0 keeps the camera
        # resolution. A 1920x1080 bgr8 frame is 6 MB, which at 4 Hz backs up a
        # Foxglove connection over Wi-Fi by tens of seconds.
        self.declare_parameter('debug_image_width', 640)
        self.declare_parameter('debug_image_height', 480)
        self.declare_parameter('debug_jpeg_quality', 80)
        # Same as vla_inference_node's crop_aspect, so the debug image shows
        # the part of the frame the model is sent.
        self.declare_parameter('crop_aspect', 0.0)

        p = self.get_parameter
        self._hfov = float(p('hfov_deg').value)
        self._cam_h = float(p('camera_height').value)
        self._pitch = float(p('camera_pitch_deg').value)
        self._offset = float(p('camera_forward_offset').value)
        self._scales = (
            float(p('linear_scale').value),
            float(p('lateral_scale').value),
            float(p('angular_scale').value),
        )
        self._overlay = str(p('trajectory_overlay').value)
        self._inset = bool(p('show_top_down_inset').value)
        self._out_width = int(p('debug_image_width').value)
        self._out_height = int(p('debug_image_height').value)
        self._crop_aspect = float(p('crop_aspect').value)
        self._jpeg_quality = int(p('debug_jpeg_quality').value)
        self._base_frame = str(p('base_frame').value)
        self._video_path = str(p('video_path').value)
        self._video_fps = float(p('video_fps').value)
        self._writer = None

        self._bridge = CvBridge()
        self._images = _Cache()
        self._cots = _Cache()
        self._camera_info: Optional[CameraInfo] = None
        self._instruction = ''

        self.create_subscription(
            Image, str(p('image_topic').value), self._on_image,
            qos_profile_sensor_data,
        )
        info_topic = str(p('camera_info_topic').value)
        if info_topic:
            self.create_subscription(
                CameraInfo, info_topic, self._on_info, qos_profile_sensor_data
            )
        self.create_subscription(VlaCoT, 'vla/cot', self._on_cot, 10)
        self.create_subscription(VlaStatus, 'vla/status', self._on_status, 10)
        self.create_subscription(
            VlaTrajectory, 'vla/trajectory', self._on_trajectory, 10
        )
        self._image_publisher = self.create_publisher(
            Image, 'vla/debug_image', 2
        )
        # The same frame as JPEG: what to view over a network (Foxglove).
        self._compressed_publisher = self.create_publisher(
            CompressedImage, 'vla/debug_image/compressed', 2
        )
        self._path_publisher = self.create_publisher(Path, 'vla/path', 2)
        self.get_logger().info(
            f'viz: camera h {self._cam_h:.2f} m, pitch {self._pitch:+.1f} deg, '
            f'hfov {self._hfov:.1f} deg'
            + (f', camera_info {info_topic}' if info_topic else '')
            + (f', video {self._video_path}' if self._video_path else '')
        )

    # -- input --------------------------------------------------------------

    def _on_image(self, message: Image) -> None:
        self._images.put(_stamp_ns(message.header), message)

    def _on_info(self, message: CameraInfo) -> None:
        self._camera_info = message

    def _on_cot(self, message: VlaCoT) -> None:
        self._cots.put(_stamp_ns(message.header), message)

    def _on_status(self, message: VlaStatus) -> None:
        if message.instruction:
            self._instruction = message.instruction

    def _refresh_camera(self) -> None:
        """Re-read the camera parameters, so `ros2 param set` takes effect."""
        p = self.get_parameter
        self._hfov = float(p('hfov_deg').value)
        self._cam_h = float(p('camera_height').value)
        self._pitch = float(p('camera_pitch_deg').value)
        self._offset = float(p('camera_forward_offset').value)
        self._overlay = str(p('trajectory_overlay').value)
        self._inset = bool(p('show_top_down_inset').value)

    def _on_trajectory(self, trajectory: VlaTrajectory) -> None:
        """Render the step this trajectory came from."""
        self._refresh_camera()
        stamp = _stamp_ns(trajectory.header)
        metric = cumulative_metric(trajectory, self._scales)
        self._publish_path(trajectory, metric)

        image_msg = self._images.get(stamp)
        if image_msg is None:
            self.get_logger().warn(
                'no cached camera frame for a trajectory stamp; is the viz '
                'node on the same image topic as the inference node?',
                throttle_duration_sec=5.0,
            )
            return
        try:
            frame = self._bridge.imgmsg_to_cv2(image_msg, 'bgr8').copy()
        except Exception as exc:
            self.get_logger().warn(f'cannot decode frame: {exc}',
                                   throttle_duration_sec=5.0)
            return
        source_size = (frame.shape[1], frame.shape[0])
        crop = crop_box(frame.shape[1], frame.shape[0], self._crop_aspect)
        x0, y0, cw, ch = crop
        frame = frame[y0:y0 + ch, x0:x0 + cw]
        if self._out_width > 0:
            height = self._out_height if self._out_height > 0 else int(
                round(frame.shape[0] * self._out_width / frame.shape[1]))
            if (self._out_width, height) != (frame.shape[1], frame.shape[0]):
                frame = cv2.resize(frame, (self._out_width, height),
                                   interpolation=cv2.INTER_AREA)
        self._draw(frame, trajectory, metric, self._cots.get(stamp),
                   source_size, crop)
        out = self._bridge.cv2_to_imgmsg(frame, 'bgr8')
        out.header = image_msg.header
        self._image_publisher.publish(out)
        ok, jpeg = cv2.imencode(
            '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        )
        if ok:
            compressed = CompressedImage()
            compressed.header = image_msg.header
            compressed.format = 'jpeg'
            compressed.data = jpeg.tobytes()
            self._compressed_publisher.publish(compressed)
        self._write_video(frame)

    # -- drawing --------------------------------------------------------------

    def _intrinsics(self, width, height, source_size=None, crop=None):
        """
        Pinhole intrinsics for a frame of width x height pixels.

        They are computed for the camera frame (source_size), shifted by the
        centre crop (x0, y0, crop_width, crop_height) and scaled per axis to
        the drawn frame, which stays right when the debug image is cropped or
        resized to a different aspect ratio.
        """
        src_w, src_h = source_size or (width, height)
        info = self._camera_info
        if info is not None and info.width == src_w and info.height == src_h:
            k = info.k
            fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        else:
            fx = (src_w / 2.0) / math.tan(math.radians(self._hfov) / 2.0)
            fy, cx, cy = fx, src_w / 2.0, src_h / 2.0
        x0, y0, crop_w, crop_h = crop or (0, 0, src_w, src_h)
        sx, sy = width / crop_w, height / crop_h
        return (fx * sx, fy * sy, (cx - x0) * sx, (cy - y0) * sy)

    def _draw(self, frame, trajectory, metric, cot, source_size=None,
              crop=None):
        h, w = frame.shape[:2]
        scale = max(w / 640.0, 0.5)
        thick = max(1, int(round(2 * scale)))

        notes = []
        if len(metric) >= 2:
            intrinsics = self._intrinsics(w, h, source_size, crop)
            offset = self._offset
            if self._overlay != 'projected':
                edge = bottom_edge_distance(intrinsics, h, self._cam_h,
                                            self._pitch)
                if edge is None:
                    notes.append('path: camera looks above the floor; '
                                 'check camera_pitch_deg')
                else:
                    offset -= edge
            pixels = project_floor(
                metric[:, :2], w, h, intrinsics,
                self._cam_h, self._pitch, offset,
            )
            self._path_on_frame(frame, pixels, scale)

        lines = []
        if self._instruction:
            lines.append(self._instruction)
        if cot is not None:
            for key, color in (('apos', APOS_COLOR), ('opos', OPOS_COLOR)):
                point = getattr(cot, key)
                if point.has_pixel and cot.frame_width and cot.frame_height:
                    u = point.u * w / cot.frame_width
                    v = point.v * h / cot.frame_height
                    self._marker(frame, (int(round(u)), int(round(v))),
                                 color, key + (' (edge)' if point.clamped
                                               else ''), scale)
                elif point.state not in ('', 'none'):
                    lines.append(f'{key}: {point.state}')
            if cot.raw_text:
                lines.append(cot.raw_text)
        if len(metric) >= 2:
            dt = trajectory.dt if trajectory.dt > 0 else 1.0
            v = metric[1, 0] / dt
            wz = metric[1, 2] / dt
            latency = f', {cot.latency_ms:.0f} ms' if cot is not None and \
                cot.latency_ms else ''
            lines.append(f'v {v:+.2f} m/s  w {wz:+.2f} rad/s{latency}')
        if not trajectory.valid:
            lines.append(f'INVALID: {trajectory.status}')
        self._text_panel(frame, lines + notes, scale)
        if self._inset:
            self._top_down_inset(frame, metric, scale)

        if trajectory.status == 'stop' or (cot is not None and cot.stop):
            cv2.putText(frame, 'STOP', (int(w - 110 * scale), int(h * 0.3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1 * scale, STOP_COLOR,
                        max(2, thick), cv2.LINE_AA)

    @staticmethod
    def _path_on_frame(frame, pixels, scale):
        """
        Draw the projected path onto the frame.

        A dark outline under a bright line keeps it readable on any
        background; the executed (first) waypoint is the larger yellow dot.
        Off-frame parts are clipped by OpenCV.
        """
        line_w = max(2, int(round(4 * scale)))
        points = [None if not np.isfinite(u) else (int(round(u)), int(round(v)))
                  for u, v in pixels]
        for color, width in (((0, 0, 0), line_w + 3), (TRAJ_COLOR, line_w)):
            for a, b in zip(points[:-1], points[1:]):
                if a is not None and b is not None:
                    cv2.line(frame, a, b, color, width, cv2.LINE_AA)
        for i, pt in enumerate(points):
            if i == 0 or pt is None:
                continue
            radius = int(round((9 if i == 1 else 5) * scale))
            color = FIRST_COLOR if i == 1 else TRAJ_COLOR
            cv2.circle(frame, pt, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)

    @staticmethod
    def _marker(frame, pt, color, label, scale):
        r = int(round(10 * scale))
        cv2.circle(frame, pt, r, color, max(2, int(2 * scale)), cv2.LINE_AA)
        cv2.line(frame, (pt[0] - r, pt[1]), (pt[0] + r, pt[1]), color, 1)
        cv2.line(frame, (pt[0], pt[1] - r), (pt[0], pt[1] + r), color, 1)
        cv2.putText(frame, label, (pt[0] + r + 3, pt[1] - r),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color,
                    max(1, int(scale)), cv2.LINE_AA)

    @staticmethod
    def _text_panel(frame, lines, scale):
        """
        Draw the text at the top of the frame.

        At the top rather than the bottom: the bottom edge is where the floor
        near the robot, the near waypoints and a clamped apos appear.
        """
        if not lines:
            return
        line_h = int(round(18 * scale))
        bottom = line_h * len(lines) + int(8 * scale)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], bottom), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, text in enumerate(lines):
            cv2.putText(frame, text[:110],
                        (int(6 * scale), line_h * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale,
                        (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)

    @staticmethod
    def _top_down_inset(frame, metric, scale, forward_m=3.0):
        """
        Draw the trajectory from above in the bottom-right corner.

        Always readable, unlike the floor projection: with a level or
        upward-pitched camera the first metres in front of the robot, where
        the near waypoints lie, are below the bottom edge of the image.
        Robot at the bottom centre facing up; grid lines every 0.5 m.
        """
        size = int(round(150 * scale))
        h, w = frame.shape[:2]
        x0, y0 = w - size - int(6 * scale), h - size - int(6 * scale)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + size, y0 + size), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        px_per_m = (size - 10) / forward_m
        origin = (x0 + size // 2, y0 + size - 5)

        def to_px(x, y):
            return (int(round(origin[0] - y * px_per_m)),
                    int(round(origin[1] - x * px_per_m)))

        for k in range(1, int(forward_m / 0.5) + 1):
            yy = int(round(origin[1] - k * 0.5 * px_per_m))
            cv2.line(frame, (x0, yy), (x0 + size, yy), (70, 70, 70), 1)
        cv2.line(frame, (origin[0], y0), (origin[0], y0 + size), (70, 70, 70), 1)
        previous = to_px(0.0, 0.0)
        for i, (x, y, _) in enumerate(metric[1:], start=1):
            pt = to_px(x, y)
            cv2.line(frame, previous, pt, TRAJ_COLOR, max(1, int(scale)),
                     cv2.LINE_AA)
            cv2.circle(frame, pt, 4 if i == 1 else 2,
                       FIRST_COLOR if i == 1 else TRAJ_COLOR, -1, cv2.LINE_AA)
            previous = pt
        tri = np.array([[origin[0], origin[1] - 8], [origin[0] - 5, origin[1]],
                        [origin[0] + 5, origin[1]]], np.int32)
        cv2.fillPoly(frame, [tri], (255, 255, 255))
        cv2.putText(frame, f'{forward_m:.0f} m', (x0 + 3, y0 + int(12 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale, (200, 200, 200), 1,
                    cv2.LINE_AA)

    # -- outputs --------------------------------------------------------------

    def _publish_path(self, trajectory, metric):
        path = Path()
        path.header.stamp = trajectory.header.stamp
        path.header.frame_id = trajectory.header.frame_id or self._base_frame
        for x, y, yaw in metric:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)
        self._path_publisher.publish(path)

    def _write_video(self, frame):
        if not self._video_path:
            return
        if self._writer is None:
            h, w = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                self._video_path, cv2.VideoWriter_fourcc(*'mp4v'),
                self._video_fps, (w, h),
            )
        self._writer.write(frame)

    def destroy_node(self) -> bool:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VlaVizNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
