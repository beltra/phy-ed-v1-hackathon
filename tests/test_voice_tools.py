import json
import importlib.util
import sys
import time

from elevenlabs.types import ClientToolConfigInput

from brain.events import Event
from brain.registry import REPO_ROOT, load_registry
from brain.tools import Brain, tool_specs
from brain.voice import EventBridge, PushToTalkAudio, register_tools


def load_create_agent():
    spec = importlib.util.spec_from_file_location("create_agent", REPO_ROOT / "scripts" / "create_agent.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["create_agent"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeConversation:
    def __init__(self, connected=True):
        self.connected = connected
        self.messages, self.updates = [], []

    def send_user_message(self, text):
        if not self.connected:
            raise RuntimeError("Session not started or websocket not connected.")
        self.messages.append(text)

    def send_contextual_update(self, text):
        if not self.connected:
            raise RuntimeError("Session not started or websocket not connected.")
        self.updates.append(text)


def leaves_have_descriptions(schema):
    if schema.get("type") != "object" and not schema.get("description"):
        return False
    ok = all(leaves_have_descriptions(v) for v in schema.get("properties", {}).values())
    return ok and (leaves_have_descriptions(schema["items"]) if "items" in schema else True)


def test_every_tool_converts_to_a_valid_client_tool():
    mod = load_create_agent()
    specs = tool_specs(load_registry())
    assert specs
    for spec in specs:
        tool = mod.to_client_tool(spec)
        assert tool["type"] == "client" and tool["expects_response"] is True
        assert tool["name"] == spec["name"] and tool["description"]
        assert leaves_have_descriptions(tool["parameters"])
        parsed = ClientToolConfigInput.model_validate({k: v for k, v in tool.items() if k != "type"})
        assert parsed.name == spec["name"]
    run_plan = next(mod.to_client_tool(s) for s in specs if s["name"] == "run_plan")
    assert run_plan["parameters"]["properties"]["steps"]["items"]["enum"] == sorted(load_registry())


def test_agent_config_has_all_tools_and_prompt():
    mod = load_create_agent()
    cfg = mod.build_conversation_config("gemini-3.5-flash", "voice", "eleven_v4_turbo")
    names = [t["name"] for t in cfg["agent"]["prompt"]["tools"]]
    assert names == [s["name"] for s in tool_specs(load_registry())]
    assert "[robot event]" in cfg["agent"]["prompt"]["prompt"]


def test_agent_prompt_lists_every_skill_with_aliases():
    mod = load_create_agent()
    skills = load_registry()
    cfg = mod.build_conversation_config("gemini-3.5-flash", "voice", "eleven_v4_turbo")
    prompt = cfg["agent"]["prompt"]["prompt"]
    assert "# Skills" in prompt
    for skill in skills.values():
        assert skill.id in prompt
        assert all(alias in prompt for alias in skill.aliases)


def test_write_agent_id_replaces_only_that_line(tmp_path):
    mod = load_create_agent()
    env = tmp_path / ".env"
    env.write_text("A=1\nELEVENLABS_AGENT_ID=\nB=2\n")
    mod.write_agent_id("agent_x", env)
    assert env.read_text() == "A=1\nELEVENLABS_AGENT_ID=agent_x\nB=2\n"


def test_bridge_sends_speak_events_as_user_messages():
    bridge, conv = EventBridge(coalesce_s=0), FakeConversation()
    bridge.attach(conv)
    bridge.on_event(Event("check_passed", {"skill": "pick_place_reindeer"}))
    assert conv.messages == ["[robot event] check_passed: skill=pick_place_reindeer"]
    bridge.on_event(Event("tool_call", {"tool": "status"}))
    bridge.on_event(Event("agent_said", {"text": "hi"}))
    assert conv.messages and not conv.updates


def test_bridge_queues_until_connected_and_keeps_order():
    bridge, conv = EventBridge(coalesce_s=0), FakeConversation(connected=False)
    bridge.on_event(Event("check_failed", {"skill": "a"}))  # no conversation yet
    bridge.attach(conv)
    bridge.on_event(Event("plan_done", {}))
    assert bridge.pending_count == 2 and not conv.messages
    conv.connected = True
    bridge.flush()
    assert conv.messages == ["[robot event] check_failed: skill=a", "[robot event] plan_done"]
    assert bridge.pending_count == 0


def test_bridge_forwards_only_outcomes_and_not_the_agents_own_stop():
    bridge, conv = EventBridge(coalesce_s=0), FakeConversation()
    bridge.attach(conv)
    for kind in ("plan_started", "step_started", "retrying", "paused", "camera_note"):
        bridge.on_event(Event(kind, {}))
    bridge.on_event(Event("plan_stopped", {"by": "voice"}))
    assert conv.messages == [] and conv.updates == []
    bridge.on_event(Event("plan_stopped", {"by": "gui"}))
    assert conv.messages == ["[robot event] plan_stopped: by=gui"]


def test_bridge_joins_a_burst_of_events_into_one_message():
    import time

    bridge, conv = EventBridge(coalesce_s=0.1), FakeConversation()
    bridge.attach(conv)
    bridge.on_event(Event("check_passed", {"skill": "stack_cube_1"}))
    bridge.on_event(Event("runner_camera_released", {}))  # never forwarded
    bridge.on_event(Event("step_started", {"skill": "stack_cube_2"}))  # not narrated
    bridge.on_event(Event("check_failed", {"skill": "stack_cube_2"}))
    assert conv.messages == []
    time.sleep(0.3)
    assert conv.messages == [
        "[robot event] check_passed: skill=stack_cube_1\n[robot event] check_failed: skill=stack_cube_2"
    ]
    assert not conv.updates


class FakeClientTools:
    def __init__(self):
        self.tools = {}

    def register(self, name, handler, is_async=False):
        self.tools[name] = handler


def test_registered_tools_call_the_brain(tmp_path):
    from brain.events import EventBus
    from brain.executor import PlanExecutor
    from brain.perception import MockPerception
    from brain.runner import MockRunner

    skills = load_registry()
    bus = EventBus(tmp_path / "e.jsonl")
    brain = Brain(skills, PlanExecutor(skills, MockRunner(speed=100.0), MockPerception(), bus), MockPerception(), bus)
    tools = FakeClientTools()
    register_tools(tools, brain)
    assert set(tools.tools) == set(brain.handlers)
    result = tools.tools["status"]({"tool_call_id": "t1"})
    # A JSON string, not an object: the server closes the socket on an object result.
    assert isinstance(result, str) and isinstance(json.loads(result), dict)
    assert [e.data.get("tool") for e in bus.history if e.kind == "tool_call"] == ["status"]
    deadline = time.time() + 5
    while brain.executor.busy and time.time() < deadline:
        time.sleep(0.01)


def test_push_to_talk_gates_mic_audio():
    sent = []
    audio = PushToTalkAudio()
    audio._input_callback = sent.append
    audio._on_mic(b"\x01\x02" * 4)
    assert sent[-1] == bytes(8)
    assert audio.toggle() is True
    audio._on_mic(b"\x01\x02" * 4)
    assert sent[-1] == b"\x01\x02" * 4
    assert audio.toggle() is False
