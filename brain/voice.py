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
import json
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
BRIDGE_IGNORED_KINDS = {"tool_call", "tool_result", "user_said", "agent_said"}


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

    Spoken events become user messages (the agent replies); other events become silent
    contextual updates, rate limited. The conversation raises RuntimeError from its send
    methods until the websocket is up, which is how "not connected" is detected.
    """

    def __init__(self, *, max_queued: int = 50, context_min_interval_s: float = CONTEXT_MIN_INTERVAL_S) -> None:
        self.conversation: Any = None
        self._pending: deque[tuple[str, str]] = deque(maxlen=max_queued)
        self._lock = threading.Lock()
        self._context_min_interval_s = context_min_interval_s
        self._last_context = 0.0

    def attach(self, conversation: Any) -> None:
        self.conversation = conversation

    def on_event(self, event: Event) -> None:
        if event.kind in BRIDGE_IGNORED_KINDS:
            return
        if event.speak:
            self._send("message", event.text())
        else:
            now = time.monotonic()
            if now - self._last_context < self._context_min_interval_s:
                return
            self._last_context = now
            self._send("context", event.text())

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


class PushToTalkAudio:
    """AudioInterface over sounddevice: 16 kHz mono int16, mic gated by push-to-talk.

    While push-to-talk is off the interface still sends silent frames, so the connection sees a
    steady stream but the agent hears nothing (no echo or room noise triggers it).
    """

    def __init__(self, input_device: int | str | None = None, output_device: int | str | None = None) -> None:
        self.talking = threading.Event()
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
        self._input_callback(data if self.talking.is_set() else bytes(len(data)))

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
        while not self._stop.is_set():
            try:
                speaker.write(self._out_queue.get(timeout=0.25))
            except queue.Empty:
                pass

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
    audio = PushToTalkAudio(device(args.input_device), device(args.output_device))
    ended = threading.Event()

    def ptt_toggle() -> dict[str, Any]:
        on = audio.toggle()
        bus.publish("mic_state", on=on)
        return {"ok": True, "on": on}

    brain.ptt_toggle = ptt_toggle  # the dashboard's push-to-talk button calls this

    def send_text(text: str) -> dict[str, Any]:
        """Typed message, from the terminal or the dashboard, sent as if spoken."""
        try:
            conversation.send_user_message(text)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        bus.publish("user_said", text=text, typed=True)
        return {"ok": True}

    brain.send_text = send_text
    bus.publish("mic_state", on=False)

    def on_agent(text: str) -> None:
        bus.publish("agent_said", text=text)
        print(f"\n  agent: {text}")

    def on_user(text: str) -> None:
        bus.publish("user_said", text=text)
        print(f"\n  you: {text}")

    def on_disconnect(details: Any) -> None:
        print(f"\nsession ended: {details}")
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
        closer = threading.Thread(target=conversation.end_session, daemon=True)
        closer.start()
        closer.join(timeout=5)


if __name__ == "__main__":
    main()
