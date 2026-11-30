"""One continuous top-camera stream shared by the GUI and perception.

Between skills the hub owns the V4L2 camera and captures from it. A V4L2 camera can be
streamed by one process only, so before each `lerobot-rollout` the hub releases the device
and relays the frames the rollout publishes on its Foxglove WebSocket server instead
(`--display_mode=foxglove --display_compressed_images=true`). After the rollout it reopens
the camera.

latest() returns (jpeg, timestamp, source) with source "camera", "rollout" or "none".
latest_state() returns the rollout's last joint positions (/observation/state), or None.
During a handover the last frame is kept with its original timestamp and source, so a
viewer sees a frozen frame rather than a blank one and can judge staleness from the time.
"""

from __future__ import annotations

import json
import struct
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect as ws_connect

from brain.frames import FRAMES_DIR, _encode_jpeg, open_capture, save_jpeg

CaptureFactory = Callable[[], Any]

# foxglove-sdk 0.25.3 accepts only this subprotocol; "foxglove.websocket.v1" gets HTTP 400.
FOXGLOVE_SUBPROTOCOLS = ["foxglove.sdk.v1", "foxglove.websocket.v1"]
_OP_MESSAGE_DATA = 0x01
# Binary MessageData frame: opcode u8, subscription id u32 LE, log time u64 LE, payload.
_MESSAGE_HEADER = struct.Struct("<BIQ")
# foxglove.CompressedImage protobuf fields: 1 timestamp, 2 data, 3 format, 4 frame_id.
_FIELD_DATA = 2
_FIELD_FORMAT = 3

STATE_TOPIC = "/observation/state"

FRESH_S = 0.5
GRAB_WAIT_S = 2.0
REOPEN_INTERVAL_S = 1.0
RECONNECT_INTERVAL_S = 0.2
MAX_READ_FAILURES = 30


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def decode_compressed_image(payload: bytes) -> tuple[bytes, str]:
    """Returns (data, format) from a protobuf-encoded foxglove.CompressedImage."""
    data, fmt = b"", ""
    pos = 0
    while pos < len(payload):
        key, pos = _read_varint(payload, pos)
        field, wire = key >> 3, key & 0x07
        if wire == 0:
            _, pos = _read_varint(payload, pos)
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        elif wire == 2:
            length, pos = _read_varint(payload, pos)
            chunk = payload[pos : pos + length]
            pos += length
            if field == _FIELD_DATA:
                data = bytes(chunk)
            elif field == _FIELD_FORMAT:
                fmt = chunk.decode("utf-8", "replace")
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
    return data, fmt


class CameraHub:
    def __init__(
        self,
        index: int,
        width: int = 640,
        height: int = 480,
        fourcc: str = "MJPG",
        fps: float = 10,
        foxglove_port: int = 8766,
        topic: str = "/observation/images/top",
        frames_dir: Path = FRAMES_DIR,
        foxglove_host: str = "127.0.0.1",
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fourcc = fourcc
        self.fps = fps
        self.foxglove_port = foxglove_port
        self.foxglove_host = foxglove_host
        self.topic = topic
        self.frames_dir = frames_dir
        self.capture_factory = capture_factory or (lambda: open_capture(index, width, height, fourcc))
        self.last_path: Path | None = None
        self.is_relaying = False

        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._stamp = 0.0
        self._source = "none"
        self._seq = 0
        self._capture_stop = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._relay_stop = threading.Event()
        self._relay_thread: threading.Thread | None = None
        self._ws = None
        self._ws_lock = threading.Lock()
        self._state: tuple[list[float], float, int] | None = None

    # Frame store

    def _publish(self, jpeg: bytes | None, source: str) -> None:
        with self._cond:
            self._jpeg = jpeg
            self._stamp = time.time() if jpeg is not None else 0.0
            self._source = source if jpeg is not None else "none"
            self._seq += 1
            self._cond.notify_all()

    def latest_state(self) -> tuple[list[float], float, int] | None:
        """(joint positions, time.monotonic() of arrival, sequence number) from the running rollout."""
        with self._cond:
            return self._state

    def latest(self) -> tuple[bytes | None, float, str]:
        with self._cond:
            return self._jpeg, self._stamp, self._source

    def grab(self) -> bytes:
        """A frame at most FRESH_S old (waits up to GRAB_WAIT_S for one), saved to frames_dir."""
        deadline = time.monotonic() + GRAB_WAIT_S
        with self._cond:
            while True:
                if self._jpeg is not None and time.time() - self._stamp <= FRESH_S:
                    jpeg = self._jpeg
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"no fresh frame from camera hub (source {self._source})")
                self._cond.wait(remaining)
        self.last_path = save_jpeg(jpeg, self.frames_dir)
        return jpeg

    # Lifecycle

    def start(self) -> None:
        self._start_capture()

    def stop(self) -> None:
        self._stop_relay()
        self._stop_capture()
        self._publish(None, "none")

    def release_for_rollout(self) -> None:
        """Releases the camera (blocks until it is closed) and relays the rollout's frames."""
        with self._cond:
            self._state = None
        self._stop_capture()
        self._start_relay()

    def resume_after_rollout(self) -> None:
        self._stop_relay()
        self._start_capture()

    # Camera capture

    def _start_capture(self) -> None:
        if self._capture_thread and self._capture_thread.is_alive():
            return
        self._capture_stop.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="camera-hub-capture", daemon=True)
        self._capture_thread.start()

    def _stop_capture(self) -> None:
        self._capture_stop.set()
        if self._capture_thread:
            self._capture_thread.join()
            self._capture_thread = None

    def _capture_loop(self) -> None:
        interval = 1.0 / self.fps
        while not self._capture_stop.is_set():
            try:
                cap = self.capture_factory()
            except Exception:
                cap = None
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._publish(None, "none")
                self._capture_stop.wait(REOPEN_INTERVAL_S)
                continue
            try:
                failures = 0
                next_due = 0.0
                while not self._capture_stop.is_set() and failures < MAX_READ_FAILURES:
                    # grab() runs at the camera's own rate so the driver queue never holds
                    # stale frames; only frames that are due get decoded and re-encoded.
                    if not cap.grab():
                        failures += 1
                        self._capture_stop.wait(0.02)
                        continue
                    now = time.monotonic()
                    if now < next_due:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        failures += 1
                        continue
                    failures = 0
                    next_due = now + interval
                    self._publish(_encode_jpeg(frame), "camera")
            except Exception as exc:
                print(f"[camera_hub] capture error on camera {self.index}: {exc}", file=sys.stderr)
            finally:
                cap.release()
            if not self._capture_stop.is_set():
                self._publish(None, "none")
                self._capture_stop.wait(REOPEN_INTERVAL_S)

    # Foxglove relay

    def _start_relay(self) -> None:
        if self._relay_thread and self._relay_thread.is_alive():
            return
        self._relay_stop.clear()
        self.is_relaying = True
        self._relay_thread = threading.Thread(target=self._relay_loop, name="camera-hub-relay", daemon=True)
        self._relay_thread.start()

    def _stop_relay(self) -> None:
        self._relay_stop.set()
        with self._ws_lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
        if self._relay_thread:
            self._relay_thread.join()
            self._relay_thread = None
        self.is_relaying = False

    def _relay_loop(self) -> None:
        uri = f"ws://{self.foxglove_host}:{self.foxglove_port}"
        while not self._relay_stop.is_set():
            try:
                with ws_connect(uri, subprotocols=FOXGLOVE_SUBPROTOCOLS, open_timeout=1.0, max_size=None) as ws:
                    with self._ws_lock:
                        self._ws = ws
                    try:
                        if not self._relay_stop.is_set():
                            self._relay_session(ws)
                    finally:
                        with self._ws_lock:
                            self._ws = None
            except (OSError, WebSocketException, TimeoutError, ValueError):
                pass
            self._relay_stop.wait(RECONNECT_INTERVAL_S)

    def _relay_session(self, ws) -> None:
        # One subscription for the image topic and one for the joint positions.
        wanted = {self.topic: 1, STATE_TOPIC: 2}
        channels: dict[int, int] = {}  # channel id -> subscription id
        while not self._relay_stop.is_set():
            try:
                message = ws.recv(timeout=0.5)
            except TimeoutError:
                continue
            if isinstance(message, str):
                msg = json.loads(message)
                if msg.get("op") == "advertise":
                    subs = []
                    for channel in msg.get("channels", []):
                        sub = wanted.get(channel.get("topic"))
                        if sub is not None and sub not in channels.values():
                            channels[channel["id"]] = sub
                            subs.append({"id": sub, "channelId": channel["id"]})
                    if subs:
                        ws.send(json.dumps({"op": "subscribe", "subscriptions": subs}))
                elif msg.get("op") == "unadvertise":
                    for cid in msg.get("channelIds", []):
                        channels.pop(cid, None)
                continue
            if len(message) < _MESSAGE_HEADER.size or message[0] != _OP_MESSAGE_DATA:
                continue
            _, sub_id, _ = _MESSAGE_HEADER.unpack_from(message)
            payload = message[_MESSAGE_HEADER.size :]
            if sub_id == wanted[self.topic]:
                data, fmt = decode_compressed_image(payload)
                if data and fmt.lower() in ("jpeg", "jpg"):
                    self._publish(data, "rollout")
            elif sub_id == wanted[STATE_TOPIC]:
                self._publish_state(payload)

    def _publish_state(self, payload: bytes) -> None:
        try:
            scalars = json.loads(payload)["scalars"]
            values = [float(s["value"]) for s in scalars]
        except (ValueError, KeyError, TypeError):
            return
        with self._cond:
            seq = self._state[2] + 1 if self._state else 1
            self._state = (values, time.monotonic(), seq)
