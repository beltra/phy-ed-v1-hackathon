"""Voice session: an ElevenLabs conversation whose client tools are the brain's tools.

  uv run python -m brain.voice [backend args]

Terminal keys (type the key, then Enter):
  <Enter> alone  toggle push-to-talk; the mic sends audio only while it is ON
  s              stop the plan now, locally, without the LLM
  q              stop the plan and quit
  anything else  sent to the agent as a typed message

The agent id comes from ELEVENLABS_AGENT_ID (written by scripts/create_agent.py).
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import queue
import select
import signal
import sys
import threading
import time
from collections import deque
from typing import Any, Callable

from brain.app import add_backend_args, build_brain
from brain.events import Event
from brain.tools import Brain

SAMPLE_RATE = 16000
MIC_BLOCK_FRAMES = 1600  # 100 ms at 16 kHz; short blocks keep push-to-talk release responsive
CONTEXT_MIN_INTERVAL_S = 2.0
# Spoken events come in bursts (check_passed and the next step_started in the same millisecond).
# Each user message gets its own reply, so a burst sent one by one makes the agent say the same
# thing two or three times; events this close together go out as one message instead.
COALESCE_S = 0.8
BRIDGE_IGNORED_KINDS = {
    "tool_call", "tool_result", "user_said", "agent_said", "voice_state", "mic_level", "voice_session",
    "step_starting",
}
DRAIN_GAP_S = 0.4  # no output audio for this long after the last chunk: the agent has finished talking
LEVEL_MIN_INTERVAL_S = 0.1  # mic_level is published at most 10 Hz


def register_tools(client_tools: Any, brain: Brain) -> None:
    """Register every brain tool as an ElevenLabs client tool that calls brain.call."""

    def make_handler(name: str) -> Callable[[dict], Any]:
        def handler(params: dict) -> Any:
            clean = {k: v for k, v in params.items() if k != "tool_call_id"}
            result = brain.call(name, clean)
            # The ElevenLabs server rejects a client_tool_result whose result is a JSON object
            # (closes the socket with 1008 "Invalid message received"); send a JSON string.
            return json.dumps(result, default=str)

        return handler

    for name in brain.handlers:
        client_tools.register(name, make_handler(name), is_async=False)


class EventBridge:
    """Forward bus events into the conversation, queueing while it is not connected.

    Spoken events become user messages (the agent replies), joined into one message when they
    arrive within coalesce_s of each other. A stop the agent asked for is not echoed back (it
    already said so). Other events are not forwarded: they add tokens to every later LLM call,
    and the agent gets progress from the status tool when asked. The conversation
    raises RuntimeError from its send methods until the websocket is up, which is how "not
    connected" is detected.
    """

    def __init__(self, *, max_queued: int = 50, context_min_interval_s: float = CONTEXT_MIN_INTERVAL_S,
                 coalesce_s: float = COALESCE_S) -> None:
        self.conversation: Any = None
        self._pending: deque[tuple[str, str]] = deque(maxlen=max_queued)
        self._lock = threading.Lock()
        self._context_min_interval_s = context_min_interval_s
        self._last_context = 0.0
        self._coalesce_s = coalesce_s
        self._burst: list[str] = []
        self._burst_lock = threading.Lock()
        self._burst_timer: threading.Timer | None = None

    def attach(self, conversation: Any) -> None:
        self.conversation = conversation

    def on_event(self, event: Event) -> None:
        if event.kind in BRIDGE_IGNORED_KINDS or event.kind.startswith("runner_"):
            return
        if event.kind == "plan_stopped" and event.data.get("by") == "voice":
            return
        if not event.speak:
            return
        if self._coalesce_s <= 0:
            self._send("message", event.text())
            return
        with self._burst_lock:
            self._burst.append(event.text())
            if self._burst_timer is None:
                self._burst_timer = threading.Timer(self._coalesce_s, self._send_burst)
                self._burst_timer.daemon = True
                self._burst_timer.start()

    def _send_burst(self) -> None:
        with self._burst_lock:
            texts, self._burst, self._burst_timer = self._burst, [], None
        if texts:
            self._send("message", "\n".join(texts))

    def flush(self) -> None:
        self._send(None, None)

    def _send(self, mode: str | None, text: str | None) -> None:
        with self._lock:
            if mode is not None:
                self._pending.append((mode, text or ""))
            while self._pending:
                kind, body = self._pending[0]
                conv = self.conversation
                if conv is None:
                    return
                try:
                    if kind == "message":
                        conv.send_user_message(body)
                    else:
                        conv.send_contextual_update(body)
                except Exception:
                    return  # not connected yet or the socket dropped; keep it queued
                self._pending.popleft()

    @property
    def pending_count(self) -> int:
        return len(self._pending)


class VoiceStateTracker:
    """Derive the pill state (idle, listening, thinking, speaking) and publish it on the bus.

    A transcript or typed line starts a turn (thinking); the first output audio chunk of the
    turn ends it (speaking, with the latency from the user line); a quiet output queue ends the
    speech. Methods are called from the audio and conversation threads.
    """

    def __init__(self, bus: Any, clock: Callable[[], float] = time.monotonic) -> None:
        self._bus = bus
        self._clock = clock
        self._lock = threading.Lock()
        self.state = "idle"
        self._talking = False
        self._user_at: float | None = None
        self._last_level = 0.0

    def _set(self, state: str, **extra: Any) -> None:
        self.state = state
        self._bus.publish("voice_state", state=state, **extra)

    def on_ptt(self, on: bool) -> None:
        with self._lock:
            self._talking = on
            if on and self.state != "listening":
                self._set("listening")
            elif not on and self.state == "listening":
                self._set("idle")

    def on_user_text(self) -> None:
        with self._lock:
            self._user_at = self._clock()
            if self.state != "thinking":
                self._set("thinking")

    def on_agent_audio(self) -> None:
        with self._lock:
            if self.state == "speaking":
                return
            latency = None if self._user_at is None else round((self._clock() - self._user_at) * 1000)
            self._user_at = None
            if latency is None:
                self._set("speaking")
            else:
                self._set("speaking", latency_ms=latency)

    def on_output_drained(self) -> None:
        with self._lock:
            if self.state == "speaking":
                self._set("listening" if self._talking else "idle")

    def on_mic_samples(self, data: bytes) -> None:
        now = self._clock()
        with self._lock:
            if not self._talking or now - self._last_level < LEVEL_MIN_INTERVAL_S:
                return
            self._last_level = now
        samples = array.array("h", data[: len(data) // 2 * 2])
        rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768 if samples else 0.0
        self._bus.publish("mic_level", transient=True, rms=round(min(rms, 1.0), 3))


class PushToTalkAudio:
    """AudioInterface over sounddevice: 16 kHz mono int16, mic gated by push-to-talk.

    While push-to-talk is off the interface still sends silent frames, so the connection sees a
    steady stream but the agent hears nothing (no echo or room noise triggers it).
    """

    def __init__(
        self,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        tracker: VoiceStateTracker | None = None,
    ) -> None:
        self.talking = threading.Event()
        self.tracker = tracker
        self._input_device = input_device
        self._output_device = output_device
        self._input_callback: Callable[[bytes], None] | None = None
        self._out_queue: queue.Queue[bytes] = queue.Queue()
        self._stop = threading.Event()
        self._streams: list[Any] = []
        self._writer: threading.Thread | None = None

    def set_talking(self, on: bool) -> None:
        self.talking.set() if on else self.talking.clear()

    def toggle(self) -> bool:
        self.set_talking(not self.talking.is_set())
        return self.talking.is_set()

    def _on_mic(self, data: bytes) -> None:
        if self._input_callback is None:
            return
        talking = self.talking.is_set()
        if talking and self.tracker is not None:
            self.tracker.on_mic_samples(data)
        self._input_callback(data if talking else bytes(len(data)))

    def start(self, input_callback: Callable[[bytes], None]) -> None:
        import sounddevice as sd

        self._input_callback = input_callback
        self._stop.clear()
        mic = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=MIC_BLOCK_FRAMES,
            device=self._input_device,
            callback=lambda indata, frames, time_info, status: self._on_mic(bytes(indata)),
        )
        speaker = sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=self._output_device)
        self._streams = [mic, speaker]
        mic.start()
        speaker.start()
        self._writer = threading.Thread(target=self._write_loop, args=(speaker,), daemon=True)
        self._writer.start()

    def _write_loop(self, speaker: Any) -> None:
        playing_since_write: float | None = None
        while not self._stop.is_set():
            try:
                chunk = self._out_queue.get(timeout=0.1)
            except queue.Empty:
                if playing_since_write is not None and time.monotonic() - playing_since_write >= DRAIN_GAP_S:
                    playing_since_write = None
                    if self.tracker is not None:
                        self.tracker.on_output_drained()
                continue
            speaker.write(chunk)
            playing_since_write = time.monotonic()

    def stop(self) -> None:
        # abort() rather than stop(): stop() drains the output buffer and can block a blocked
        # write in the writer thread, which then hangs shutdown. The writer is a daemon thread
        # and exits on _stop, so it is not joined.
        self._stop.set()
        for stream in self._streams:
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass
        self._streams = []

    def output(self, audio: bytes) -> None:
        if self.tracker is not None:
            self.tracker.on_agent_audio()
        self._out_queue.put(audio)

    def interrupt(self) -> None:
        try:
            while True:
                self._out_queue.get_nowait()
        except queue.Empty:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Voice session over the brain's tools. Keys (then Enter): empty line = toggle push-to-talk, "
        "s = stop plan, q = quit, other text = send to agent.",
    )
    add_backend_args(ap)
    ap.add_argument("--agent-id", default=None, help="default: ELEVENLABS_AGENT_ID")
    ap.add_argument("--requires-auth", action="store_true", help="agent has authentication enabled (signed URL)")
    ap.add_argument("--input-device", default=None, help="sounddevice input device (index or name)")
    ap.add_argument("--output-device", default=None, help="sounddevice output device (index or name)")
    args = ap.parse_args()

    brain = build_brain(args)  # also loads .env
    agent_id = args.agent_id or os.environ.get("ELEVENLABS_AGENT_ID", "")
    if not agent_id:
        sys.exit("no agent id: run scripts/create_agent.py or set ELEVENLABS_AGENT_ID")

    from elevenlabs import ElevenLabs
    from elevenlabs.conversational_ai.conversation import ClientTools, Conversation

    def device(value: str | None) -> int | str | None:
        return int(value) if value is not None and value.isdigit() else value

    bus = brain.bus
    bridge = EventBridge()
    bus.subscribe(bridge.on_event)
    bus.subscribe(lambda e: e.speak and print(f"\n  {e.text()}"))

    client_tools = ClientTools()
    register_tools(client_tools, brain)
    tracker = VoiceStateTracker(bus)
    audio = PushToTalkAudio(device(args.input_device), device(args.output_device), tracker)
    ended = threading.Event()

    def ptt_toggle(on: bool | None = None) -> dict[str, Any]:
        """Flip the mic, or set it explicitly (press-and-hold sends on=True, then on=False)."""
        if on is None:
            on = audio.toggle()
        else:
            audio.set_talking(on)
        bus.publish("mic_state", on=on)
        tracker.on_ptt(on)
        return {"ok": True, "on": on}

    brain.ptt_toggle = ptt_toggle  # the dashboard's push-to-talk button calls this

    def send_text(text: str) -> dict[str, Any]:
        """Typed message, from the terminal or the dashboard, sent as if spoken."""
        try:
            conversation.send_user_message(text)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        bus.publish("user_said", text=text, typed=True)
        tracker.on_user_text()
        return {"ok": True}

    brain.send_text = send_text
    bus.publish("mic_state", on=False)

    def on_agent(text: str) -> None:
        bus.publish("agent_said", text=text)
        print(f"\n  agent: {text}")

    def on_user(text: str) -> None:
        bus.publish("user_said", text=text)
        tracker.on_user_text()
        print(f"\n  you: {text}")

    def on_disconnect(details: Any) -> None:
        print(f"\nsession ended: {details}")
        brain.voice_connected = False
        bus.publish("voice_session", on=False)
        ended.set()

    conversation = Conversation(
        ElevenLabs(),
        agent_id,
        requires_auth=args.requires_auth,
        audio_interface=audio,
        client_tools=client_tools,
        callback_agent_response=on_agent,
        callback_user_transcript=on_user,
        callback_disconnect=on_disconnect,
    )
    bridge.attach(conversation)
    conversation.start_session()
    brain.voice_connected = True
    bus.publish("voice_session", on=True)
    print(f"agent {agent_id}   events log: {bus.log_path}")
    print("Enter = toggle mic (OFF now)   s = stop plan   q = quit   other text = message to agent")

    try:
        while not ended.is_set():
            bridge.flush()
            if not select.select([sys.stdin], [], [], 0.5)[0]:
                continue
            line = sys.stdin.readline()
            if line == "":
                break
            line = line.strip()
            if line == "":
                print("  mic ON (talk, then press Enter)" if ptt_toggle()["on"] else "  mic OFF")
            elif line == "s":
                print("  stop:", brain.executor.stop("key"))
            elif line == "q":
                break
            else:
                r = send_text(line)
                if not r["ok"]:
                    print(f"  not sent: {r['error']}")
    except KeyboardInterrupt:
        pass
    finally:
        # A second Ctrl-C during shutdown must not leave the arm running: stop the plan first.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print("\n  shutting down: stopping the plan, closing the session")
        brain.executor.stop("voice exit")
        brain.voice_connected = False
        closer = threading.Thread(target=conversation.end_session, daemon=True)
        closer.start()
        closer.join(timeout=5)


if __name__ == "__main__":
    main()
