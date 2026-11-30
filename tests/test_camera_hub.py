import socket
import threading
import time

import cv2
import foxglove
import numpy as np
import pytest
from foxglove.channels import CompressedImageChannel
from foxglove.messages import CompressedImage, Timestamp

from brain.camera_hub import CameraHub, decode_compressed_image

TOPIC = "/observation/images/top"


def _jpeg(value: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((16, 16, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


class FakeCapture:
    """Mimics cv2.VideoCapture for one exclusive device: a second open fails."""

    held = threading.Lock()

    def __init__(self, value: int = 128, rate_hz: float = 30.0) -> None:
        self.value = value
        self.rate_hz = rate_hz
        self.opened = FakeCapture.held.acquire(blocking=False)

    def isOpened(self) -> bool:
        return self.opened

    def grab(self) -> bool:
        time.sleep(1.0 / self.rate_hz)
        return self.opened

    def retrieve(self):
        return True, np.full((16, 16, 3), self.value, np.uint8)

    def release(self) -> None:
        if self.opened:
            self.opened = False
            FakeCapture.held.release()


class FakeRollout:
    """A Foxglove server publishing JPEG CompressedImage the way lerobot's foxglove backend does."""

    def __init__(self, jpeg: bytes, port: int, topic: str = TOPIC) -> None:
        self.context = foxglove.Context()
        self.server = foxglove.start_server(host="127.0.0.1", port=port, context=self.context)
        self.channel = CompressedImageChannel(topic=topic, context=self.context)
        self.jpeg = jpeg
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._publish, daemon=True)
        self._thread.start()

    def _publish(self) -> None:
        while not self._stop.is_set():
            ns = time.time_ns()
            self.channel.log(
                CompressedImage(
                    timestamp=Timestamp(sec=ns // 1_000_000_000, nsec=ns % 1_000_000_000),
                    frame_id="top", data=self.jpeg, format="jpeg",
                )
            )
            self._stop.wait(0.03)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self.server.stop()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def hub_factory(tmp_path):
    hubs = []

    def make(**kw):
        kw.setdefault("capture_factory", lambda: FakeCapture())
        hub = CameraHub(0, fps=20, frames_dir=tmp_path / "frames", **kw)
        hubs.append(hub)
        return hub

    yield make
    for hub in hubs:
        hub.stop()


def test_decode_compressed_image_matches_sdk_encoding():
    payload = CompressedImage(
        timestamp=Timestamp(sec=3, nsec=4), frame_id="top", data=b"\xff\xd8abc\xff\xd9", format="jpeg"
    ).encode()
    assert decode_compressed_image(payload) == (b"\xff\xd8abc\xff\xd9", "jpeg")


def test_camera_stream_and_grab(hub_factory, tmp_path):
    hub = hub_factory()
    assert hub.latest() == (None, 0.0, "none")
    hub.start()
    assert wait_for(lambda: hub.latest()[2] == "camera")
    jpeg, stamp, _ = hub.latest()
    assert jpeg[:2] == b"\xff\xd8" and abs(time.time() - stamp) < 1
    grabbed = hub.grab()
    assert hub.last_path is not None and hub.last_path.parent == tmp_path / "frames"
    assert hub.last_path.read_bytes() == grabbed


def test_missing_camera_reports_none(hub_factory):
    class Missing:
        def isOpened(self):
            return False

        def release(self):
            pass

    hub = hub_factory(capture_factory=Missing)
    hub.start()
    time.sleep(0.2)
    assert hub.latest() == (None, 0.0, "none")
    with pytest.raises(RuntimeError):
        hub.grab()


def test_handover_camera_rollout_camera(hub_factory):
    rollout_jpeg = _jpeg(30)
    port = free_port()
    hub = hub_factory(foxglove_port=port)
    hub.start()
    assert wait_for(lambda: hub.latest()[2] == "camera")

    hub.release_for_rollout()
    # The device is free: the rollout process could open it now.
    probe = FakeCapture()
    assert probe.isOpened()
    probe.release()

    fake = FakeRollout(rollout_jpeg, port)
    try:
        assert wait_for(lambda: hub.latest()[2] == "rollout")
        assert hub.latest()[0] == rollout_jpeg
        assert hub.grab() == rollout_jpeg
    finally:
        fake.close()

    hub.resume_after_rollout()
    assert not hub.is_relaying
    assert wait_for(lambda: hub.latest()[2] == "camera")


def test_relay_waits_for_late_server(hub_factory):
    port = free_port()
    hub = hub_factory(foxglove_port=port)
    hub.start()
    assert wait_for(lambda: hub.latest()[2] == "camera")
    rollout_jpeg = _jpeg(200)
    hub.release_for_rollout()
    time.sleep(0.5)
    assert hub.latest()[2] == "camera"  # last camera frame kept while no server is up
    fake = FakeRollout(rollout_jpeg, port)
    try:
        assert wait_for(lambda: hub.latest()[0] == rollout_jpeg)
    finally:
        fake.close()
        hub.resume_after_rollout()


def test_stop_releases_everything(hub_factory):
    hub = hub_factory()
    hub.start()
    assert wait_for(lambda: hub.latest()[2] == "camera")
    hub.stop()
    assert hub.latest() == (None, 0.0, "none")
    probe = FakeCapture()
    assert probe.isOpened()
    probe.release()


def test_relays_joint_positions_from_the_rollout(hub_factory):
    # Same channel, schema and message shape as lerobot's foxglove backend (_log_foxglove_scalars).
    from lerobot.utils.foxglove_visualization import _SCALARS_SCHEMA

    port = free_port()
    hub = hub_factory(foxglove_port=port)
    hub.start()
    hub.release_for_rollout()
    fake = FakeRollout(_jpeg(30), port)
    state = foxglove.Channel("/observation/state", schema=_SCALARS_SCHEMA, message_encoding="json",
                             context=fake.context)
    stop = threading.Event()

    def publish():
        while not stop.is_set():
            state.log({"scalars": [{"label": f"j{i}.pos", "value": float(i)} for i in range(6)]})
            stop.wait(0.03)

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        assert wait_for(lambda: hub.latest_state() is not None)
        values, _, seq = hub.latest_state()
        assert values == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        assert wait_for(lambda: hub.latest_state()[2] > seq)
        assert wait_for(lambda: hub.latest()[2] == "rollout")  # images still relayed
    finally:
        stop.set()
        thread.join()
        fake.close()
    hub.resume_after_rollout()
    hub.release_for_rollout()
    assert hub.latest_state() is None  # cleared for the next rollout
