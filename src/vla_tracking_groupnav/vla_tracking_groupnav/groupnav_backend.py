"""
groupnav implementation of the vla_tracking backend contract.

groupnav is a LightNav-0 fine-tune. The model runs in the LightNav-0 server
(image lightnav:latest, TASK=vln, BACKEND=vllm_local), which keeps the frame
history per session. This backend is only a client of that server, so the ROS
side needs no GPU and no vLLM, and the deployed model is served by exactly the
code that GroupFPV closed-loop evaluation used.

Wire protocol: LightNav-0 docs/PROTOCOL.md (login -> reset -> next{seq, image,
instruction}). Client behaviour mirrors groupnav/gs/eval_policy_gs.py class
LightNav: a fresh connection per task, JPEG quality 90, one frame per step.

Waypoint convention (PROTOCOL.md, "Waypoint convention"): each row of
actions.actions is a cumulative robot-local pose [forward_m, lateral_m,
yaw_rad] one step of DT later than the previous row, relative to the robot at
the current frame. GroupFPV closed loop drives the first row as
v = clip(x / DT, v_max), w = clip(yaw / DT, w_max), lateral dropped, with
DT 0.25 s, v_max 1.0 m/s, w_max 1.5 rad/s (run.json of every groupnav eval).
"""

import io
import json
import os
import time
from typing import Any, Mapping, Optional

import numpy as np

from vla_tracking.backend_interface import (
    BackendError,
    BackendNotConfiguredError,
    BackendNotReadyError,
    Observation,
    Prediction,
)

DEFAULT_SERVER_URL = 'ws://127.0.0.1:8053'
SERVER_URL_ENV = 'GROUPNAV_SERVER_URL'

#: Seconds between consecutive predicted poses, and the frame period the
#: checkpoint was trained on (eval_config.json video_fps 4; GroupFPV DT 0.25).
CHECKPOINT_DT = 0.25

#: Full-speed values used to normalize the metric waypoints. They are the
#: GroupFPV closed-loop v_max / w_max, so with the executor scales set to the
#: same numbers (config/groupnav.yaml) the executed command is exactly the
#: evaluated one. Lateral has no evaluated value; 1.0 m/s is [our choice] and
#: irrelevant with lateral_policy drop.
FULL_LINEAR = 1.0
FULL_LATERAL = 1.0
FULL_ANGULAR = 1.5

JPEG_QUALITY = 90
RECV_TIMEOUT = 60.0
DEFAULT_FRAME_ID = 'base_link'


class GroupnavBackend:
    """Drives a LightNav-0 server session through the backend contract."""

    def __init__(self):
        """Create an unconfigured backend; nothing is connected yet."""
        self._url: Optional[str] = None
        self._ws = None
        self._instruction: Optional[str] = None
        self._seq = 0
        self._send_size = None
        self._crop_aspect = 0.0
        self._frame_id = DEFAULT_FRAME_ID
        self._client_id = f'groupnav_ros_{os.getpid()}'
        self._last_server_ms = 0.0
        self._last_roundtrip_ms = 0.0
        self._configured = False

    # -- contract ---------------------------------------------------------

    @property
    def name(self) -> str:
        """Return the identifier recorded in published trajectories."""
        return 'groupnav'

    def configure(self, config: Mapping[str, Any]) -> None:
        """Check that the server answers; the session opens on reset()."""
        if self._configured:
            return
        self._url = (
            config.get('server_url')
            or os.environ.get(SERVER_URL_ENV)
            or DEFAULT_SERVER_URL
        )
        size = config.get('send_size')
        self._send_size = tuple(int(v) for v in size) if size else None
        self._crop_aspect = float(config.get('crop_aspect', 0.0) or 0.0)
        self._frame_id = str(config.get('frame_id', DEFAULT_FRAME_ID))
        try:
            self._connect()
        except Exception as exc:
            raise BackendError(
                f'cannot reach the LightNav server at {self._url}: '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        finally:
            self._close()
        self._configured = True

    def reset(self, instruction: str) -> None:
        """Open a fresh server session, discarding the old frame history."""
        if not self._configured:
            raise BackendNotConfiguredError(
                'configure() must succeed before reset()'
            )
        self._close()
        try:
            self._connect()
        except Exception as exc:
            raise BackendError(
                f'cannot open a session at {self._url}: '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        self._instruction = instruction
        self._seq = 0

    def infer(self, observation: Observation) -> Prediction:
        """Send one frame and turn the answer into a normalized trajectory."""
        if not self._configured:
            raise BackendNotConfiguredError(
                'configure() must succeed before infer()'
            )
        if self._ws is None or self._instruction is None:
            raise BackendNotReadyError('reset() must be called before infer()')

        jpeg, sent_size = self._encode(observation.rgb)
        started = time.perf_counter()
        try:
            data = self._call({
                'action': 'next',
                'data': {
                    'seq': self._seq,
                    'image': _b64(jpeg),
                    'instruction': observation.instruction,
                },
            })
        except Exception as exc:
            raise BackendError(
                f'server call failed: {type(exc).__name__}: {exc}'
            ) from exc
        self._last_roundtrip_ms = (time.perf_counter() - started) * 1000.0
        self._seq += 1
        return self._to_prediction(data, observation.stamp_ns, sent_size)

    def shutdown(self) -> None:
        """Close the session. Safe to call more than once."""
        self._close()

    def describe(self):
        """Report the server and conversion constants for the startup log."""
        return {
            'backend': 'groupnav (LightNav-0 server client)',
            'server_url': str(self._url),
            'dt': f'{CHECKPOINT_DT:.3f} s',
            'normalized by': (
                f'{FULL_LINEAR} m/s, {FULL_LATERAL} m/s, '
                f'{FULL_ANGULAR} rad/s'
            ),
            'send_size': str(self._send_size or 'camera size'),
            'crop_aspect': (f'{self._crop_aspect:.4f} (centre crop)'
                            if self._crop_aspect > 0 else 'off'),
        }

    @property
    def timing_breakdown(self) -> str:
        """Server-side versus round-trip latency of the last step."""
        return (
            f'server {self._last_server_ms:.0f} ms, '
            f'round trip {self._last_roundtrip_ms:.0f} ms'
        )

    # -- conversion ---------------------------------------------------------

    def _to_prediction(self, data, stamp_ns, sent_size) -> Prediction:
        """Map one `next` answer to a Prediction (PROTOCOL.md 'next')."""
        rc = data.get('rc')
        self._last_server_ms = float(data.get('latency_ms') or 0.0)
        cot = _cot_from(data, sent_size, self._last_server_ms)
        if rc not in (0, None) or 'actions' not in data:
            # A failed step: the protocol leaves it to the client to reuse its
            # last action or stop. An invalid trajectory is never executed,
            # and the executor's timeout stops the base.
            return Prediction(
                waypoints=np.zeros((1, 3)),
                dt=CHECKPOINT_DT,
                frame_id=self._frame_id,
                stamp_ns=stamp_ns,
                valid=False,
                warming_up=False,
                status=f'server rc {rc}: {str(data.get("msg"))[:200]}',
                cot=cot,
            )

        actions = data['actions']
        rows = actions.get('actions') if isinstance(actions, dict) else actions
        metric = np.asarray(rows or [[0.0, 0.0, 0.0]], dtype=np.float64)
        if metric.ndim != 2 or metric.shape[1] != 3:
            return Prediction(
                waypoints=np.zeros((1, 3)),
                dt=CHECKPOINT_DT,
                frame_id=self._frame_id,
                stamp_ns=stamp_ns,
                valid=False,
                warming_up=False,
                status=f'unexpected waypoint shape {metric.shape}',
                cot=cot,
            )
        stop = bool(data.get('stop'))
        if stop:
            # A stop is an all-zero chunk already; zeroing it again makes
            # the "stand still" command independent of decode noise.
            metric = np.zeros_like(metric)
        # Row 0 is the origin in the contract; the server's rows start one
        # step ahead, so prepend the current pose.
        waypoints = np.vstack([np.zeros((1, 3)), metric])
        waypoints /= np.array([FULL_LINEAR, FULL_LATERAL, FULL_ANGULAR])

        finite = bool(np.all(np.isfinite(waypoints)))
        return Prediction(
            waypoints=waypoints,
            dt=CHECKPOINT_DT,
            frame_id=self._frame_id,
            stamp_ns=stamp_ns,
            valid=finite,
            warming_up=False,
            status=(
                ('stop' if stop else 'ok') if finite
                else 'server produced non-finite waypoints'
            ),
            stop=stop and finite,
            cot=cot,
        )

    def _encode(self, rgb: np.ndarray):
        """JPEG-encode a frame, centre-cropped and resized when configured."""
        from PIL import Image

        from vla_tracking.image_crop import crop_box

        x0, y0, cw, ch = crop_box(rgb.shape[1], rgb.shape[0], self._crop_aspect)
        image = Image.fromarray(rgb[y0:y0 + ch, x0:x0 + cw])
        if self._send_size and image.size != self._send_size:
            image = image.resize(self._send_size, Image.BILINEAR)
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=JPEG_QUALITY)
        return buffer.getvalue(), image.size

    # -- transport ------------------------------------------------------------

    def _connect(self) -> None:
        """Open a connection, then login and reset as the protocol requires."""
        from websockets.sync.client import connect

        self._ws = connect(
            self._url, max_size=64 * 1024 * 1024, open_timeout=30
        )
        self._call({'action': 'login', 'data': {'clientId': self._client_id}})
        self._call({'action': 'reset', 'data': {}})

    def _call(self, message) -> dict:
        """Send one request and return the data of its answer."""
        self._ws.send(json.dumps(message))
        answer = json.loads(self._ws.recv(timeout=RECV_TIMEOUT))
        data = answer.get('data', {})
        if message['action'] != 'next' and data.get('rc') not in (0, None):
            raise BackendError(
                f'{message["action"]} answered rc {data.get("rc")}: '
                f'{data.get("msg")}'
            )
        return data

    def _close(self) -> None:
        """Close the connection if one is open."""
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None


def _b64(data: bytes) -> str:
    """Base64-encode bytes as text."""
    import base64
    return base64.b64encode(data).decode()


def _cot_from(data, sent_size, latency_ms):
    """Collect the pointing payload and raw tokens (PROTOCOL.md 'pointing')."""
    pointing = data.get('pointing') or {}
    frame_size = pointing.get('frame_size') or list(sent_size)

    def channel(key):
        state = pointing.get(f'{key}_state', 'none')
        return {
            'state': state,
            'px': pointing.get(f'{key}_px'),
            'clamped': bool(pointing.get(f'{key}_clamped')),
        }

    return {
        'frame_size': frame_size,
        'apos': channel('apos'),
        'opos': channel('opos'),
        'raw_text': data.get('raw_text') or '',
        'latency_ms': latency_ms,
    }
