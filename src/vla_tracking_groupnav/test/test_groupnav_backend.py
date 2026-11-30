"""
Tests for the groupnav backend against an in-process fake LightNav server.

The fake speaks the LightNav-0 wire protocol (docs/PROTOCOL.md: login, reset,
next) and answers deterministically from the frame and the session's frame
count, so the shared conformance suite can check that reset() really starts a
new server session. A live test against a real server runs only when
GROUPNAV_SERVER_URL is set.
"""

import hashlib
import io
import json
import os
import threading

import numpy as np
import pytest

from vla_tracking.backend_conformance import check_conformance
from vla_tracking.backend_interface import BackendError, Observation
from vla_tracking_groupnav.groupnav_backend import (
    CHECKPOINT_DT,
    FULL_ANGULAR,
    GroupnavBackend,
)

websockets = pytest.importorskip('websockets')
from websockets.sync.server import serve  # noqa: E402,I100

HORIZON = 10


def _answer(jpeg_b64, frames_seen, instruction):
    """Deterministic fake model output for one frame."""
    import base64

    from PIL import Image

    raw = base64.b64decode(jpeg_b64)
    width, height = Image.open(io.BytesIO(raw)).size
    digest = hashlib.sha256(raw + bytes([frames_seen])).digest()
    step = 0.05 + digest[0] / 255.0 * 0.2
    yaw = (digest[1] / 255.0 - 0.5) * 0.2
    if 'stop' in instruction:
        rows = [[0.0, 0.0, 0.0]] * HORIZON
    else:
        rows = [[step * (i + 1), 0.0, yaw * (i + 1)] for i in range(HORIZON)]
    return {
        'rc': 0,
        'actions': {'step': frames_seen, 'actions': rows},
        'stop': 'stop' in instruction,
        'latency_ms': 12.5,
        'raw_text': f'<apos_{digest[2]}><opos_{digest[3]}><act_l0_0>',
        'pointing': {
            'mode': 'grid', 'frame_size': [width, height],
            'apos_px': [width * 0.5, height * 0.75], 'opos_px': None,
            'apos_clamped': False, 'opos_clamped': False,
            'apos_state': 'point', 'opos_state': 'not_visible',
        },
    }


class FakeServer:
    """A LightNav-protocol server on a free localhost port."""

    def __init__(self):
        """Start serving in a background thread."""
        self.sizes = []
        self.server = serve(self._handle, '127.0.0.1', 0)
        self.port = self.server.socket.getsockname()[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()

    @property
    def url(self):
        """Return the server URL."""
        return f'ws://127.0.0.1:{self.port}'

    def _handle(self, ws):
        frames = 0
        for text in ws:
            message = json.loads(text)
            action, data = message['action'], message.get('data', {})
            if action == 'reset':
                frames = 0
                ws.send(json.dumps({'action': 'reset', 'data': {'rc': 0}}))
            elif action == 'next':
                frames += 1
                ws.send(json.dumps({'action': 'next', 'data': dict(
                    _answer(data['image'], frames, data['instruction']),
                    seq=data['seq'],
                )}))
            else:
                ws.send(json.dumps({'action': action, 'data': {'rc': 0}}))

    def close(self):
        """Stop serving."""
        self.server.shutdown()


@pytest.fixture
def server():
    """Provide a running fake server."""
    fake = FakeServer()
    yield fake
    fake.close()


def _frame(seed, shape=(120, 160)):
    return np.random.default_rng(seed).integers(
        0, 255, size=shape + (3,), dtype=np.uint8
    )


def test_satisfies_the_shared_contract(server):
    """Check the backend passes the same conformance suite as the others."""
    report = check_conformance(
        GroupnavBackend, {'server_url': server.url}, frame_shape=(120, 160)
    )
    assert report['waypoint_count'] == HORIZON + 1
    assert report['dt'] == pytest.approx(CHECKPOINT_DT)
    assert report['frame_id'] == 'base_link'


def test_normalization_and_origin(server):
    """Check row 0 is the origin and yaw is divided by the full angular."""
    backend = GroupnavBackend()
    backend.configure({'server_url': server.url})
    backend.reset('join the group')
    prediction = backend.infer(Observation(_frame(1), 7, 'join the group'))
    assert np.array_equal(prediction.waypoints[0], np.zeros(3))
    data = _answer(backend_last_jpeg(backend, _frame(1)), 1, 'join the group')
    expected = np.asarray(data['actions']['actions'][0])
    assert prediction.waypoints[1, 0] == pytest.approx(expected[0])
    assert prediction.waypoints[1, 2] == pytest.approx(
        expected[2] / FULL_ANGULAR)
    assert prediction.valid and not prediction.stop
    assert prediction.cot['apos']['state'] == 'point'
    assert prediction.cot['opos']['px'] is None
    assert prediction.cot['frame_size'] == [160, 120]
    backend.shutdown()


def backend_last_jpeg(backend, rgb):
    """Reproduce the JPEG the backend sends for a frame."""
    import base64
    jpeg, _ = backend._encode(rgb)
    return base64.b64encode(jpeg).decode()


def test_stop_is_a_valid_zero_trajectory(server):
    """Check a stop answer is executable and commands zero."""
    backend = GroupnavBackend()
    backend.configure({'server_url': server.url})
    backend.reset('please stop')
    prediction = backend.infer(Observation(_frame(2), 1, 'please stop'))
    assert prediction.stop and prediction.valid
    assert not np.any(prediction.waypoints)
    backend.shutdown()


def test_send_size_resizes_and_points_follow(server):
    """Check frames are resized and pointing uses the sent frame."""
    backend = GroupnavBackend()
    backend.configure({'server_url': server.url, 'send_size': (640, 480)})
    backend.reset('join the group')
    prediction = backend.infer(Observation(_frame(3), 1, 'join the group'))
    assert prediction.cot['frame_size'] == [640, 480]
    backend.shutdown()


def test_unreachable_server_fails_configure():
    """Check a missing server is reported at configure time."""
    backend = GroupnavBackend()
    with pytest.raises(BackendError):
        backend.configure({'server_url': 'ws://127.0.0.1:1'})


@pytest.mark.skipif(
    not os.environ.get('GROUPNAV_SERVER_URL'),
    reason='needs a running LightNav server (GROUPNAV_SERVER_URL)',
)
def test_live_server_first_prediction():
    """Check one real prediction is well formed (real server)."""
    backend = GroupnavBackend()
    backend.configure({'send_size': (640, 480)})
    backend.reset('Go over to the group and join them.')
    prediction = backend.infer(
        Observation(_frame(4, (480, 640)), 5, 'Go over to the group and join them.')
    )
    assert prediction.waypoints.shape[1] == 3
    assert prediction.stamp_ns == 5
    assert prediction.cot['raw_text']
    backend.shutdown()
