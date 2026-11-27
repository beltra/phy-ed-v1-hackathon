import struct

from brain.events import EventBus
from brain.voice import EventBridge, VoiceStateTracker


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(tmp_path):
    bus = EventBus(tmp_path / "e.jsonl")
    seen = []
    bus.subscribe(seen.append)
    clock = Clock()
    return VoiceStateTracker(bus, clock), seen, clock


def states(seen):
    return [(e.data["state"], e.data.get("latency_ms")) for e in seen if e.kind == "voice_state"]


def test_turn_goes_listening_thinking_speaking_idle(tmp_path):
    tr, seen, clock = make(tmp_path)
    tr.on_ptt(True)
    tr.on_ptt(False)
    tr.on_user_text()
    clock.t += 1.25
    tr.on_agent_audio()
    tr.on_agent_audio()  # later chunks of the same turn change nothing
    tr.on_output_drained()
    assert states(seen) == [("listening", None), ("idle", None), ("thinking", None), ("speaking", 1250), ("idle", None)]


def test_drain_returns_to_listening_while_mic_is_open(tmp_path):
    tr, seen, _ = make(tmp_path)
    tr.on_ptt(True)
    tr.on_agent_audio()
    tr.on_output_drained()
    assert states(seen)[-2:] == [("speaking", None), ("listening", None)]


def test_mic_level_is_transient_and_rate_limited(tmp_path):
    tr, seen, clock = make(tmp_path)
    loud = struct.pack("<4h", 16384, -16384, 16384, -16384)
    tr.on_mic_samples(loud)  # not talking: nothing
    tr.on_ptt(True)
    tr.on_mic_samples(loud)
    tr.on_mic_samples(loud)  # within 100 ms: dropped
    clock.t += 0.11
    tr.on_mic_samples(loud)
    levels = [e.data["rms"] for e in seen if e.kind == "mic_level"]
    assert levels == [0.5, 0.5]
    assert tr._bus.history[-1].kind == "voice_state"


def test_bridge_does_not_forward_voice_telemetry():
    sent = []

    class Conv:
        def send_contextual_update(self, t):
            sent.append(t)

        def send_user_message(self, t):
            sent.append(t)

    bridge = EventBridge()
    bridge.attach(Conv())
    from brain.events import Event

    for kind in ("voice_state", "mic_level", "voice_session"):
        bridge.on_event(Event(kind=kind, data={}))
    assert sent == []
