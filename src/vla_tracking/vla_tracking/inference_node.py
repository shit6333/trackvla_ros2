"""
ROS 2 node that turns camera frames and an instruction into a trajectory.

The node owns the ROS surface and the task lifecycle; the model lives behind
the backend contract and owns its own temporal state. The node publishes no
velocity command: converting a trajectory into motion is the trajectory
executor's job, so that a model failure can never actuate the base directly.
"""

import signal
import threading
import time
from typing import Optional

from cv_bridge import CvBridge
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import (
    MutuallyExclusiveCallbackGroup,
    ReentrantCallbackGroup,
)
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from vla_tracking.backend_interface import BackendError, Observation
from vla_tracking.backend_loader import load_backend
from vla_tracking.image_buffer import LatestFrame, SharpestFrame

from vla_tracking_interfaces.action import TrackTarget
from vla_tracking_interfaces.msg import (
    CotPoint,
    VlaCoT,
    VlaStatus,
    VlaTrajectory,
    Waypoint2D,
)

NANOSECONDS_PER_SECOND = 1_000_000_000

#: On a stop prediction, end the goal as succeeded.
STOP_FINISH = 'finish'

#: On a stop prediction, command zero and keep inferring until cancelled.
STOP_CONTINUE = 'continue'

STOP_BEHAVIORS = (STOP_FINISH, STOP_CONTINUE)


class VlaInferenceNode(Node):
    """Serves TrackTarget goals by driving a VLA backend over camera frames."""

    def __init__(self, **kwargs):
        """Declare parameters, load the backend, and open the ROS surface."""
        super().__init__('vla_inference_node', **kwargs)

        self.declare_parameter('backend', 'fake')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('inference_rate', 10.0)
        self.declare_parameter('max_image_age', 0.5)
        self.declare_parameter('status_rate', 5.0)
        # Backend configuration. Empty strings mean "fall back to the
        # environment", so no developer path is ever baked into a default.
        self.declare_parameter('model_dir', '')
        self.declare_parameter('source_path', '')
        self.declare_parameter('require_cuda', True)
        self.declare_parameter('history_length', 0)
        # Used by backends that talk to a model server (groupnav). Empty or
        # zero keeps the backend's own default or environment variable.
        self.declare_parameter('server_url', '')
        self.declare_parameter('send_width', 0)
        self.declare_parameter('send_height', 0)
        # Centre-crop each frame to this width/height ratio before sending;
        # 0 sends the whole frame. 1.3333 = the 4:3 frames the groupnav
        # checkpoint was trained on.
        self.declare_parameter('crop_aspect', 0.0)
        # Motion-blur filter: > 0 keeps the frames of the last sharpest_window seconds and
        # sends the sharpest of them (variance of the Laplacian); 0 = newest frame only.
        self.declare_parameter('sharpest_window', 0.0)
        # What a prediction with stop=True does to the goal; see STOP_*.
        # Read again at the start of every goal, so `ros2 param set` switches
        # it between tasks without restarting the node.
        self.declare_parameter('stop_behavior', STOP_FINISH)
        self._stop_behavior = self._read_stop_behavior()

        self._base_frame = self._string_parameter('base_frame')
        self._inference_period = 1.0 / max(
            self.get_parameter('inference_rate').value, 1e-3
        )
        self._max_image_age_ns = int(
            self.get_parameter('max_image_age').value * NANOSECONDS_PER_SECOND
        )

        self._bridge = CvBridge()
        window = float(self.get_parameter('sharpest_window').value)
        self._latest = SharpestFrame(window) if window > 0 else LatestFrame()

        self._state_lock = threading.Lock()
        self._task_state = VlaStatus.IDLE
        self._instruction = ''
        self._predictions_published = 0
        self._last_inference_duration = 0.0
        self._last_observation_stamp_ns = 0
        self._error_message = ''

        self._backend_name = self._string_parameter('backend')
        self._backend = None
        self._backend_ready = False
        self._configure_backend()

        sensor_group = MutuallyExclusiveCallbackGroup()
        timer_group = MutuallyExclusiveCallbackGroup()
        action_group = ReentrantCallbackGroup()

        self._trajectory_publisher = self.create_publisher(
            VlaTrajectory, 'vla/trajectory', 1
        )
        self._status_publisher = self.create_publisher(
            VlaStatus, 'vla/status', 10
        )
        self._cot_publisher = self.create_publisher(VlaCoT, 'vla/cot', 10)
        self._image_subscription = self.create_subscription(
            Image,
            self._string_parameter('image_topic'),
            self._on_image,
            qos_profile_sensor_data,
            callback_group=sensor_group,
        )

        self._goal_lock = threading.Lock()
        self._active_goal = None
        # Held around each backend call and around preempting a task, so a
        # preempted task can never be mid-call when the next task resets the
        # backend (a server backend shares one connection between tasks).
        self._step_lock = threading.Lock()
        self._action_server = ActionServer(
            self,
            TrackTarget,
            'vla/track_target',
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            handle_accepted_callback=self._on_goal_accepted,
            cancel_callback=self._on_cancel,
            callback_group=action_group,
        )

        self._status_timer = self.create_timer(
            1.0 / max(self.get_parameter('status_rate').value, 1e-3),
            self._publish_status,
            callback_group=timer_group,
        )

        self.get_logger().info(
            f'backend {self._backend_name!r} ready={self._backend_ready}, '
            f'inference rate '
            f'{self.get_parameter("inference_rate").value:.1f} Hz'
        )

    # -- setup ------------------------------------------------------------

    def _read_stop_behavior(self) -> str:
        """Read and check stop_behavior."""
        value = self._string_parameter('stop_behavior')
        if value not in STOP_BEHAVIORS:
            raise ValueError(
                f'stop_behavior must be one of {STOP_BEHAVIORS}, got {value!r}'
            )
        return value

    def _string_parameter(self, name: str) -> str:
        """Read a string parameter."""
        return str(self.get_parameter(name).value)

    def _configure_backend(self) -> None:
        """
        Load and configure the backend, surviving a failure as ERROR state.

        A model that cannot load must not take the node down: the node still
        has to answer goals so an operator can see why nothing is tracking.
        """
        config = {
            'model_dir': self._string_parameter('model_dir') or None,
            'source_path': self._string_parameter('source_path') or None,
            'require_cuda': bool(self.get_parameter('require_cuda').value),
            'frame_id': self._base_frame,
        }
        history_length = int(self.get_parameter('history_length').value)
        if history_length > 0:
            config['history_length'] = history_length
        if self._string_parameter('server_url'):
            config['server_url'] = self._string_parameter('server_url')
        send_size = (
            int(self.get_parameter('send_width').value),
            int(self.get_parameter('send_height').value),
        )
        if send_size[0] > 0 and send_size[1] > 0:
            config['send_size'] = send_size
        crop_aspect = float(self.get_parameter('crop_aspect').value)
        if crop_aspect > 0.0:
            config['crop_aspect'] = crop_aspect

        try:
            self._backend = load_backend(self._backend_name)
            self._backend.configure(config)
            self._backend_ready = True
            self._log_backend_health()
        except Exception as exc:
            self._backend = None
            self._backend_ready = False
            with self._state_lock:
                self._task_state = VlaStatus.ERROR
                self._error_message = (
                    f'backend {self._backend_name!r} failed to configure: '
                    f'{type(exc).__name__}: {exc}'
                )
            self.get_logger().error(self._error_message)

    def _log_backend_health(self) -> None:
        """
        Report what actually loaded, before the first frame arrives.

        Provenance comes from the backend's optional describe(), so device and
        checkpoint identity reach the log without this package importing a
        model library.
        """
        describe = getattr(self._backend, 'describe', None)
        if not callable(describe):
            return
        try:
            details = describe()
        except Exception as exc:
            self.get_logger().warn(
                f'backend describe() raised {type(exc).__name__}: {exc}'
            )
            return
        for key, value in details.items():
            self.get_logger().info(f'  {key}: {value}')

    # -- sensor ------------------------------------------------------------

    def _on_image(self, message: Image) -> None:
        """
        Store the newest frame. Must stay cheap: inference happens elsewhere.

        cv_bridge does the conversion rather than a manual reshape because
        sensor_msgs/Image allows a row stride larger than width * channels,
        and a naive reshape corrupts every frame from such a camera.
        """
        try:
            rgb = self._bridge.imgmsg_to_cv2(message, desired_encoding='rgb8')
        except Exception as exc:
            self.get_logger().warn(
                f'dropping frame with encoding {message.encoding!r}: '
                f'{type(exc).__name__}: {exc}',
                throttle_duration_sec=5.0,
            )
            return

        stamp_ns = (
            message.header.stamp.sec * NANOSECONDS_PER_SECOND
            + message.header.stamp.nanosec
        )
        if stamp_ns == 0:
            stamp_ns = self.get_clock().now().nanoseconds
        self._latest.put(rgb, stamp_ns)

    # -- action lifecycle ---------------------------------------------------

    def _on_goal(self, goal_request) -> GoalResponse:
        """Accept any goal that names a target."""
        if not goal_request.instruction.strip():
            self.get_logger().warn('rejecting a goal with an empty instruction')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_goal_accepted(self, goal_handle) -> None:
        """Preempt any running task, then start this one."""
        with self._goal_lock:
            previous = self._active_goal
            self._active_goal = goal_handle
        if previous is not None and previous.is_active:
            self.get_logger().info('preempting the active tracking task')
            with self._step_lock:
                previous.abort()
        goal_handle.execute()

    def _on_cancel(self, goal_handle) -> CancelResponse:
        """Accept every cancellation request."""
        return CancelResponse.ACCEPT

    def _execute(self, goal_handle) -> TrackTarget.Result:
        """
        Run one tracking task until it is cancelled, preempted, or fails.

        Every exit path publishes a final status and leaves the backend with no
        residue from this task, so the next goal starts clean.
        """
        instruction = goal_handle.request.instruction
        try:
            self._stop_behavior = self._read_stop_behavior()
        except ValueError as exc:
            return self._finish(goal_handle, outcome='abort', message=str(exc))
        self.get_logger().info(
            f'tracking task started: {instruction!r} '
            f'(stop_behavior {self._stop_behavior})'
        )

        if not self._backend_ready:
            return self._finish(
                goal_handle,
                outcome='abort',
                message=self._error_message or 'no backend is configured',
            )

        try:
            self._backend.reset(instruction)
        except Exception as exc:
            return self._finish(
                goal_handle,
                outcome='abort',
                message=f'backend reset failed: {type(exc).__name__}: {exc}',
            )

        with self._state_lock:
            self._task_state = VlaStatus.WARMING_UP
            self._instruction = instruction
            self._predictions_published = 0
            self._error_message = ''
        self._latest.clear()

        published = 0
        next_due = time.monotonic()
        while self.context.ok():
            if not goal_handle.is_active:
                return self._finish(
                    goal_handle,
                    outcome='preempted',
                    message='preempted',
                    published=published,
                )
            if goal_handle.is_cancel_requested:
                return self._finish(
                    goal_handle,
                    outcome='cancel',
                    message='cancelled',
                    published=published,
                )

            now = time.monotonic()
            if now < next_due:
                time.sleep(min(next_due - now, self._inference_period))
                continue
            next_due = now + self._inference_period

            frame = self._latest.take()
            if frame is None:
                continue

            rgb, stamp_ns = frame
            age_ns = self.get_clock().now().nanoseconds - stamp_ns
            if 0 < self._max_image_age_ns < age_ns:
                self.get_logger().warn(
                    f'skipping a frame {age_ns / 1e6:.0f} ms old',
                    throttle_duration_sec=5.0,
                )
                continue

            try:
                with self._step_lock:
                    if not goal_handle.is_active:
                        continue
                    started = time.perf_counter()
                    prediction = self._backend.infer(
                        Observation(
                            rgb=rgb,
                            stamp_ns=stamp_ns,
                            instruction=instruction,
                        )
                    )
                    duration = time.perf_counter() - started
            except BackendError as exc:
                return self._finish(
                    goal_handle,
                    outcome='abort',
                    message=f'inference failed: {exc}',
                    published=published,
                )

            breakdown = getattr(self._backend, 'timing_breakdown', None)
            self.get_logger().info(
                f'inference {duration * 1000:.0f} ms'
                + (f' ({breakdown})' if breakdown else ''),
                throttle_duration_sec=5.0,
            )
            if self._publish_prediction(prediction, duration, goal_handle):
                published += 1
                goal_handle.publish_feedback(
                    TrackTarget.Feedback(status=self._status_message())
                )
                if prediction.stop and self._stop_behavior == STOP_FINISH:
                    return self._finish(
                        goal_handle,
                        outcome='succeed',
                        message='model predicted stop',
                        published=published,
                    )

        return self._finish(
            goal_handle,
            outcome='abort',
            message='node is shutting down',
            published=published,
        )

    def _finish(
        self,
        goal_handle,
        outcome: str,
        message: str,
        published: int = 0,
    ):
        """
        Settle the goal exactly once and return to a safe idle state.

        A preempted task must not touch the shared task state, because the
        task that replaced it has already installed its own instruction and
        counters by the time this runs.
        """
        with self._goal_lock:
            still_current = self._active_goal is goal_handle
            if still_current:
                self._active_goal = None

        if still_current:
            with self._state_lock:
                if outcome == 'abort':
                    self._task_state = VlaStatus.ERROR
                    self._error_message = message
                else:
                    self._task_state = VlaStatus.STOPPED
                self._instruction = ''

        status = self._status_message()
        if goal_handle.is_active:
            if outcome == 'cancel':
                goal_handle.canceled()
            elif outcome == 'abort':
                goal_handle.abort()
            else:
                goal_handle.succeed()

        self.get_logger().info(f'tracking task ended: {message}')
        self._publish_status()
        return TrackTarget.Result(
            final_status=status,
            predictions_published=published,
            message=message,
        )

    # -- publishing ---------------------------------------------------------

    def _publish_prediction(
        self, prediction, duration: float, goal_handle
    ) -> bool:
        """
        Publish a trajectory and record the state it implies.

        Returns False without publishing when the task was preempted while
        this prediction was being computed, so a superseded target can never
        emit a trajectory that the executor would act on.
        """
        with self._goal_lock:
            if self._active_goal is not goal_handle:
                return False

        if prediction.cot is not None:
            self._publish_cot(prediction)

        message = VlaTrajectory()
        message.header.stamp.sec = int(
            prediction.stamp_ns // NANOSECONDS_PER_SECOND
        )
        message.header.stamp.nanosec = int(
            prediction.stamp_ns % NANOSECONDS_PER_SECOND
        )
        message.header.frame_id = prediction.frame_id
        message.backend_name = self._backend.name
        message.waypoints = [
            Waypoint2D(x=float(row[0]), y=float(row[1]), theta=float(row[2]))
            for row in prediction.waypoints
        ]
        message.dt = float(prediction.dt)
        message.valid = bool(prediction.valid)
        message.status = prediction.status
        self._trajectory_publisher.publish(message)

        with self._state_lock:
            self._task_state = (
                VlaStatus.WARMING_UP if prediction.warming_up
                else VlaStatus.TRACKING
            )
            self._predictions_published += 1
            self._last_inference_duration = duration
            self._last_observation_stamp_ns = prediction.stamp_ns
        return True

    def _publish_cot(self, prediction) -> None:
        """Publish a backend's chain-of-thought, stamped like its trajectory."""
        cot = prediction.cot
        message = VlaCoT()
        message.header.stamp.sec = int(
            prediction.stamp_ns // NANOSECONDS_PER_SECOND
        )
        message.header.stamp.nanosec = int(
            prediction.stamp_ns % NANOSECONDS_PER_SECOND
        )
        message.header.frame_id = prediction.frame_id
        message.backend_name = self._backend.name
        frame_size = cot.get('frame_size') or (0, 0)
        message.frame_width = int(frame_size[0])
        message.frame_height = int(frame_size[1])
        message.apos = _cot_point(cot.get('apos'))
        message.opos = _cot_point(cot.get('opos'))
        message.raw_text = str(cot.get('raw_text') or '')
        message.stop = bool(prediction.stop)
        message.latency_ms = float(cot.get('latency_ms') or 0.0)
        self._cot_publisher.publish(message)

    def _status_message(self) -> VlaStatus:
        """Snapshot the current state as a status message."""
        message = VlaStatus()
        message.header.stamp = self.get_clock().now().to_msg()
        with self._state_lock:
            message.task_state = self._task_state
            message.instruction = self._instruction
            message.predictions_published = self._predictions_published
            message.last_inference_duration = float(
                self._last_inference_duration
            )
            message.last_observation_stamp.sec = int(
                self._last_observation_stamp_ns // NANOSECONDS_PER_SECOND
            )
            message.last_observation_stamp.nanosec = int(
                self._last_observation_stamp_ns % NANOSECONDS_PER_SECOND
            )
            message.error_message = self._error_message
        message.backend_name = self._backend_name
        message.backend_ready = self._backend_ready
        return message

    def _publish_status(self) -> None:
        """Publish the current state on the status topic."""
        self._status_publisher.publish(self._status_message())

    # -- teardown -----------------------------------------------------------

    def destroy_node(self) -> bool:
        """Shut the backend down before tearing the ROS surface down."""
        if self._backend is not None:
            try:
                self._backend.shutdown()
            except Exception as exc:
                self.get_logger().warn(
                    f'backend shutdown raised {type(exc).__name__}: {exc}'
                )
            self._backend = None
        return super().destroy_node()


def _cot_point(channel) -> CotPoint:
    """Convert one pointing channel ({state, px, clamped}) to a message."""
    point = CotPoint()
    if not channel:
        point.state = 'none'
        return point
    point.state = str(channel.get('state') or 'none')
    pixel = channel.get('px')
    if pixel is not None:
        point.has_pixel = True
        point.u = float(pixel[0])
        point.v = float(pixel[1])
    point.clamped = bool(channel.get('clamped'))
    return point


def main(args: Optional[list] = None) -> None:
    """Spin the inference node on a multi-threaded executor."""
    rclpy.init(args=args)
    node = VlaInferenceNode()
    # Capped deliberately. MultiThreadedExecutor defaults to one thread per
    # CPU, and on a 24-core host those threads spin in rclpy's Python-level
    # wait loop and contend for the GIL. Measured against the simulator, that
    # stretched an inference call from about 75 ms to between one and two
    # seconds, which in turn made every trajectory too stale for the executor
    # to accept. The node needs one thread per callback group, not per core.
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    def _on_terminate(signum, frame):
        """Release the backend before the process exits."""
        executor.shutdown()

    # SIGTERM terminates a Python process without raising KeyboardInterrupt,
    # so the teardown in the finally block would otherwise be skipped.
    previous_sigterm = signal.signal(signal.SIGTERM, _on_terminate)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
