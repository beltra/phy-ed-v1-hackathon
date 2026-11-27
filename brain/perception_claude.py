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
from typing import Any

from brain.frames import FrameSource

CLI_TIMEOUT_S = 120
API_TIMEOUT_S = 60

SYSTEM_PROMPT = """\
You are the eyes of a robot arm. You see one frame from a static overhead camera looking \
straight down at a white table. The table holds small Christmas figurines (reindeer: a small \
brown figure; snowman: white body with a dark hat; Santa: red and white) and a red box. \
The orange SO-101 robot arm enters from one side and may cover part of the view; the box may \
be only partly in frame. You only describe and judge what is visible; you never control the arm.

Rules:
- Say only what you can see in this frame. A figurine that is not visible is not on the table; \
it may be hidden in the box or under the arm, which you mention in the reasoning.
- Be conservative when judging success: if you are unsure, answer that the condition is not met.
- "Inside the box" needs the object to be over the box opening or clearly inside it.

Reply with one JSON object and nothing else, with exactly these keys:
{"answer": "<short direct answer>", "visible_objects": ["reindeer", ...], \
"reasoning": "<one short sentence>", "success": <true or false>}
Use lowercase names from: reindeer, snowman, santa, box, arm. \
"success" is true only when the question is a yes/no condition and it is clearly met."""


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
    ) -> None:
        if backend not in ("api", "cli"):
            raise ValueError(f"backend must be 'api' or 'cli', got {backend!r}")
        self.frames = frames
        self.model = model
        self.backend = backend
        self.effort = effort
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

    def check(self, question: str) -> dict[str, Any]:
        start = time.monotonic()
        meta: dict[str, Any] = {"frame_path": None, "model": self.model}
        try:
            parsed = self._ask(
                f"Success check. Is this true in the frame: {question} Set success accordingly.", meta
            )
            success = _as_bool(parsed.get("success"))
            reason = str(parsed.get("reasoning") or parsed.get("answer") or "")
        except Exception as exc:  # noqa: BLE001
            success, reason = False, f"perception error: {exc}"
        return {"success": success, "reason": reason, **meta, "latency_s": round(time.monotonic() - start, 2)}

    def _ask(self, question: str, meta: dict[str, Any]) -> dict[str, Any]:
        jpeg = self.frames.grab()
        meta["frame_path"] = str(self.frames.last_path) if self.frames.last_path else None
        reply = self._ask_api(jpeg, question) if self.backend == "api" else self._ask_cli(meta, question)
        return parse_json_reply(reply)

    def _ask_api(self, jpeg: bytes, question: str) -> str:
        if self._client is None:
            import anthropic

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.Anthropic(timeout=API_TIMEOUT_S)
        # No sampling parameters (rejected by the 5.x models) and no prefill; effort keeps latency low.
        response = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.standard_b64encode(jpeg).decode("ascii"),
                            },
                        },
                        {"type": "text", "text": question},
                    ],
                }
            ],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("model refused the request")
        return "".join(b.text for b in response.content if b.type == "text")

    def _ask_cli(self, meta: dict[str, Any], question: str) -> str:
        claude = shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
        frame_path = meta["frame_path"]
        if not frame_path:
            raise RuntimeError("cli backend needs a frame saved to disk")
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
            "--system-prompt", SYSTEM_PROMPT,
            f"Image file to view with the Read tool: {frame_path}\nQuestion: {question}",
        ]
        done = subprocess.run(command, capture_output=True, text=True, timeout=CLI_TIMEOUT_S, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"claude exited {done.returncode}: {done.stderr.strip()[:200]}")
        envelope = json.loads(done.stdout)
        if envelope.get("is_error"):
            raise RuntimeError(f"claude error: {str(envelope.get('result'))[:200]}")
        return str(envelope.get("result", ""))
