"""Perception backed by Claude vision on one frame of the static top camera.

Two backends: "api" (anthropic SDK, needs ANTHROPIC_API_KEY) and "cli" (`claude -p`
reading the saved frame, for when there is no API key). Neither ever raises out of
look()/check(): errors come back as a failed check or an explanatory answer.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from brain.frames import FrameSource

CLI_TIMEOUT_S = 120
API_TIMEOUT_S = 60

SYSTEM_PROMPT = """\
You are the eyes of a robot arm. You see one frame from a static overhead camera looking \
straight down at a white table. The orange SO-101 robot arm enters from one side and may cover \
part of the view. You only describe and judge what is visible; you never control the arm.

The table is set up for one of these tasks:
{tasks}

Objects you may see: small Christmas figurines (reindeer: a small brown figure; snowman: white \
body with a dark hat; Santa: red and white) and a red box that may be only partly in frame; \
small wooden cubes in orange, red, black, green, yellow or blue, loose or stacked into a tower; \
a long wooden peg board along one edge holding coloured shapes on wooden pegs (pentagon, square, \
triangle, rectangle, cylinder) and a yellow rectangle block with two holes that may lie loose on \
the table.

Rules:
- Say only what you can see in this frame. A figurine that is not visible is not on the table; \
it may be hidden in the box or under the arm, which you mention in the reasoning.
- Be conservative when judging success: if you are unsure, answer that the condition is not met.
- "Inside the box" needs the object to be over the box opening or clearly inside it.
- A tower is cubes stacked on top of each other and standing; cubes side by side are not a tower.
- List "rectangle" only when the yellow rectangle lies loose on the table, not when it sits on \
its pegs on the board. A peg board is not a cube.

Reply with one JSON object and nothing else, with exactly these keys:
{{"answer": "<short direct answer>", "visible_objects": ["reindeer", ...], \
"task_on_table": "<task id, mixed or none>", "tower_built": <true or false>, \
"reasoning": "<one short sentence>", "success": <true or false>}}
Use lowercase names from: reindeer, snowman, santa, box, cube, tower, peg board, rectangle, arm. \
"task_on_table" is the task whose objects are on the table, "mixed" when objects of more than \
one task are there, "none" when none are. "tower_built" is true when a standing tower of three \
or more cubes is visible. "success" is true only when the question is a yes/no condition and \
it is clearly met."""

DEFAULT_TASKS = {
    "cube_tower": "cubes to stack into one tower, then push the tower forward 1 cm",
    "toy_packing": "Christmas figurines (reindeer, snowman, Santa) to put in the box",
    "pegs": "a wooden peg board with shapes on pegs and a loose yellow rectangle to put on its two pegs",
}

START_FRAME_NOTE = (
    "Two images: the first was taken just before the robot started this step, the second is now. "
)


def system_prompt(tasks: dict[str, str]) -> str:
    return SYSTEM_PROMPT.format(tasks="\n".join(f"- {k}: {v}" for k, v in tasks.items()))


def parse_json_reply(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply (tolerates code fences and prose)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError(f"no JSON object in reply: {text[:200]!r}")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() in {"true", "yes"}


class ClaudePerception:
    def __init__(
        self,
        frames: FrameSource,
        model: str = "claude-haiku-5-5",
        backend: str = "api",
        effort: str = "low",
        tasks: dict[str, str] | None = None,
    ) -> None:
        if backend not in ("api", "cli"):
            raise ValueError(f"backend must be 'api' or 'cli', got {backend!r}")
        self.frames = frames
        self.model = model
        self.backend = backend
        self.effort = effort
        self.system_prompt = system_prompt(tasks or DEFAULT_TASKS)
        self._client = None

    def look(self, question: str) -> dict[str, Any]:
        start = time.monotonic()
        meta: dict[str, Any] = {"frame_path": None, "model": self.model}
        try:
            parsed = self._ask(question, meta)
            objects = parsed.get("visible_objects", [])
            return {
                "answer": str(parsed.get("answer", "")),
                "visible_objects": [str(o) for o in objects] if isinstance(objects, list) else [],
                "task_on_table": str(parsed.get("task_on_table", "none")),
                "tower_built": _as_bool(parsed.get("tower_built")),
                "reasoning": str(parsed.get("reasoning", "")),
                **meta,
                "latency_s": round(time.monotonic() - start, 2),
            }
        except Exception as exc:  # noqa: BLE001 - perception must never raise into the brain
            return {
                "answer": f"perception error: {exc}",
                "visible_objects": [],
                "reasoning": "",
                **meta,
                "latency_s": round(time.monotonic() - start, 2),
            }

    def snapshot(self) -> bytes:
        """The current frame, kept by the caller for a later before/after check."""
        return self.frames.grab()

    def check(self, question: str, start_frame: bytes | None = None) -> dict[str, Any]:
        start = time.monotonic()
        meta: dict[str, Any] = {"frame_path": None, "model": self.model}
        try:
            prefix = START_FRAME_NOTE if start_frame else ""
            parsed = self._ask(
                f"{prefix}Success check. Is this true in the frame: {question} Set success accordingly.",
                meta,
                start_frame,
            )
            success = _as_bool(parsed.get("success"))
            reason = str(parsed.get("reasoning") or parsed.get("answer") or "")
        except Exception as exc:  # noqa: BLE001
            success, reason = False, f"perception error: {exc}"
        return {"success": success, "reason": reason, **meta, "latency_s": round(time.monotonic() - start, 2)}

    def _ask(self, question: str, meta: dict[str, Any], start_frame: bytes | None = None) -> dict[str, Any]:
        jpeg = self.frames.grab()
        meta["frame_path"] = str(self.frames.last_path) if self.frames.last_path else None
        if self.backend == "api":
            reply = self._ask_api(jpeg, question, start_frame)
        else:
            reply = self._ask_cli(meta, question, start_frame)
        return parse_json_reply(reply)

    @staticmethod
    def _image_block(jpeg: bytes) -> dict[str, Any]:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(jpeg).decode("ascii")},
        }

    def _ask_api(self, jpeg: bytes, question: str, start_frame: bytes | None = None) -> str:
        if self._client is None:
            import anthropic

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.Anthropic(timeout=API_TIMEOUT_S)
        # No sampling parameters (rejected by the 5.x models) and no prefill; effort keeps latency low.
        response = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.system_prompt,
            output_config={"effort": self.effort},
            messages=[
                {
                    "role": "user",
                    "content": [
                        *([self._image_block(start_frame)] if start_frame else []),
                        self._image_block(jpeg),
                        {"type": "text", "text": question},
                    ],
                }
            ],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("model refused the request")
        return "".join(b.text for b in response.content if b.type == "text")

    def _ask_cli(self, meta: dict[str, Any], question: str, start_frame: bytes | None = None) -> str:
        claude = shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
        frame_path = meta["frame_path"]
        if not frame_path:
            raise RuntimeError("cli backend needs a frame saved to disk")
        files = f"Image file to view with the Read tool: {frame_path}"
        if start_frame:
            start_path = Path(frame_path).with_name(Path(frame_path).stem + "_start.jpg")
            start_path.write_bytes(start_frame)
            files = f"First image (before): {start_path}\nSecond image (now): {frame_path}\nView both with the Read tool."
        # Only the Read tool is offered, so the session can view the image but not edit
        # files or run commands; settings sources are skipped to avoid hooks and project config.
        command = [
            claude, "-p",
            "--model", self.model,
            "--tools", "Read",
            "--allowedTools", "Read",
            "--no-session-persistence",
            "--setting-sources", "",
            "--output-format", "json",
            "--system-prompt", self.system_prompt,
            f"{files}\nQuestion: {question}",
        ]
        done = subprocess.run(command, capture_output=True, text=True, timeout=CLI_TIMEOUT_S, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"claude exited {done.returncode}: {done.stderr.strip()[:200]}")
        envelope = json.loads(done.stdout)
        if envelope.get("is_error"):
            raise RuntimeError(f"claude error: {str(envelope.get('result'))[:200]}")
        return str(envelope.get("result", ""))
