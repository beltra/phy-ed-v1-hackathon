"""Create or update the ElevenLabs voice agent from the brain's tool specs.

  uv run python scripts/create_agent.py            # create, or update if ELEVENLABS_AGENT_ID is set
  uv run python scripts/create_agent.py --dry-run  # print the tool names and config summary only

Reads ELEVENLABS_API_KEY from .env / the environment. After a create, the new agent id is
written into the ELEVENLABS_AGENT_ID line of .env.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

from brain.registry import load_registry, load_tasks  # noqa: E402
from brain.tools import tool_specs  # noqa: E402

AGENT_NAME = "Claudio (claudeo_bisio)"
PROMPT_PATH = REPO_ROOT / "brain" / "agent_prompt.md"
ENV_PATH = REPO_ROOT / ".env"

# Fast, non-deprecated entry of GET /v1/convai/llm/list with a "fast" service tier.
DEFAULT_LLM = "gemini-3.5-flash"
# Premade "George" voice, the default in the ElevenLabs agent docs.
DEFAULT_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"
DEFAULT_TTS_MODEL = "eleven_v4_turbo"
FIRST_MESSAGE = "Hi, I'm Claudio. What should I do?"

# look() runs a VLM call; everything else answers from local state.
RESPONSE_TIMEOUT_SECS = {"look": 60}
DEFAULT_RESPONSE_TIMEOUT_SECS = 20


def _with_descriptions(schema: dict[str, Any], fallback: str) -> dict[str, Any]:
    """Return a copy in which every property carries a description (the API rejects bare leaves)."""
    out = dict(schema)
    if "properties" in out:
        out["properties"] = {k: _with_descriptions(v, k.replace("_", " ")) for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _with_descriptions(out["items"], fallback)
    if out.get("type") != "object" and not out.get("description"):
        out["description"] = fallback
    return out


def to_client_tool(spec: dict[str, Any]) -> dict[str, Any]:
    """Convert a brain tool spec into an ElevenLabs client-tool definition.

    The API accepts the same JSON-schema subset the specs use (object / array / string with
    enum and description), so `parameters` passes through, except that every leaf must carry a description. expects_response makes
    the agent wait for the tool result before it speaks.
    """
    return {
        "type": "client",
        "name": spec["name"],
        "description": spec["description"],
        "parameters": _with_descriptions(spec["parameters"], spec["name"]),
        "expects_response": True,
        "response_timeout_secs": RESPONSE_TIMEOUT_SECS.get(spec["name"], DEFAULT_RESPONSE_TIMEOUT_SECS),
    }


TURN_TIMEOUT_S = -1
# Replies to robot events take 1.5-3.5 s: at 1.2 s most narrations started with the "On it."
# filler. 2.5 s still covers look turns (3.5-4 s).
# -1 disables the filler. With it on, every slow turn began with "On it." and the LLM, seeing
# that in its history, began repeating it more each turn.
SOFT_TIMEOUT_S = -1
MAX_SESSION_S = 3600


def skills_section() -> str:
    """Skill ids with what they move and their aliases, so the agent maps speech to ids without
    a list_skills round trip."""
    skills = load_registry()
    lines = ["# Skills", "", "Skill ids for run_plan, replace_next and query_mosaico:"]
    for s in skills.values():
        aliases = ", ".join(s.aliases) if s.aliases else "none"
        state = "trained" if s.trained else "not trained yet (it will fail)"
        feas = "" if s.target else "; no feasibility check (no target)"
        lines.append(f"- {s.id}: {s.description}; aliases: {aliases}; {state}{feas}")
    lines += ["", "# Tasks", "", "What \"do the task\" means, by what is on the table (task_on_table from look):"]
    for t in load_tasks(skills=skills).values():
        aliases = ", ".join(t.aliases) if t.aliases else "none"
        lines.append(f"- {t.id}: {t.description}; steps in order: {', '.join(t.steps)}; aliases: {aliases}")
    return "\n".join(lines) + "\n"


def build_prompt() -> str:
    return PROMPT_PATH.read_text().rstrip() + "\n\n" + skills_section()


ASR_KEYWORDS = [
    "Claudio", "reindeer", "snowman", "Santa", "figurines", "box", "gift", "cube", "cubes", "tower",
    "stack", "push", "pegs", "rectangle", "task", "stop", "wait", "continue", "demonstrations", "Mosaico",
]


def build_conversation_config(llm: str, voice_id: str, tts_model: str) -> dict[str, Any]:
    tools = [to_client_tool(s) for s in tool_specs(load_registry())]
    return {
        "agent": {
            "first_message": FIRST_MESSAGE,
            "language": "en",
            "prompt": {
                "prompt": build_prompt(),
                "llm": llm,
                "temperature": 0.3,
                "tools": tools,
                # look and the feasibility checks are independent; running them together saves a round trip.
                "enable_parallel_tool_calls": True,
            },
        },
        "tts": {"voice_id": voice_id, "model_id": tts_model},
        # Speech recognition biased towards the words the operator actually uses.
        "asr": {"keywords": ASR_KEYWORDS},
        # Push-to-talk sends silence while the mic is off, which the server counts as the user
        # not answering: with the default 7 s turn_timeout the agent asks "are you still there?".
        "turn": {
            "turn_timeout": TURN_TIMEOUT_S,
            "silence_end_call_timeout": -1,
            # The LLM speaks only after its tool calls return (look takes seconds); the platform's
            # soft-timeout filler gives the operator an early spoken cue that the request landed.
            "soft_timeout_config": {
                "timeout_seconds": SOFT_TIMEOUT_S,
                "message": "On it.",
                "additional_soft_timeout_messages": [],
                "max_soft_timeouts_per_generation": 1,
                "disable_until_first_user_message": True,
            },
        },
        "conversation": {"max_duration_seconds": MAX_SESSION_S},
    }


def write_agent_id(agent_id: str, env_path: Path = ENV_PATH) -> None:
    """Set the ELEVENLABS_AGENT_ID line in .env (append it if missing) without echoing the file."""
    text = env_path.read_text() if env_path.exists() else ""
    line = f"ELEVENLABS_AGENT_ID={agent_id}"
    if re.search(r"^ELEVENLABS_AGENT_ID=.*$", text, flags=re.M):
        text = re.sub(r"^ELEVENLABS_AGENT_ID=.*$", line, text, flags=re.M)
    else:
        text = text + ("" if text.endswith("\n") or not text else "\n") + line + "\n"
    env_path.write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default=DEFAULT_LLM)
    ap.add_argument("--voice-id", default=DEFAULT_VOICE_ID)
    ap.add_argument("--tts-model", default=DEFAULT_TTS_MODEL)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    load_dotenv(ENV_PATH)
    config = build_conversation_config(args.llm, args.voice_id, args.tts_model)
    names = [t["name"] for t in config["agent"]["prompt"]["tools"]]
    if args.dry_run:
        print(f"llm={args.llm} voice={args.voice_id} tts={args.tts_model}\ntools: {', '.join(names)}")
        return

    from elevenlabs import ElevenLabs

    client = ElevenLabs()
    agent_id = os.environ.get("ELEVENLABS_AGENT_ID", "").strip()
    if agent_id:
        client.conversational_ai.agents.update(agent_id, name=AGENT_NAME, conversation_config=config)
        print(f"updated agent {agent_id}")
    else:
        agent_id = client.conversational_ai.agents.create(name=AGENT_NAME, conversation_config=config).agent_id
        write_agent_id(agent_id)
        print(f"created agent {agent_id} (written to .env)")
    print(f"tools: {', '.join(names)}")
    print(f"dashboard: https://elevenlabs.io/app/agents/agents/{agent_id}")


if __name__ == "__main__":
    main()
