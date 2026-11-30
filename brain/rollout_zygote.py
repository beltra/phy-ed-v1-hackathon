"""A lerobot-rollout process started ahead of time, with its imports already done.

Importing lerobot, torch and the policy code takes 5-8 s per rollout on the laptop (more while
training jobs share the CPU). RolloutRunner starts this script while the previous skill is still
returning home; it imports everything, prints READY_LINE and waits. When the next skill starts,
the runner writes that skill's lerobot-rollout arguments as one JSON line on stdin and the
process runs lerobot's own entry point with them, so the rollout itself is unchanged: same code,
same log lines, same SIGINT handling.

    python brain/rollout_zygote.py [module:function | path/to/file.py:function]
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys

READY_LINE = "ROLLOUT_ZYGOTE_READY"
DEFAULT_TARGET = "lerobot.scripts.lerobot_rollout:main"
# Policy code imported up front too; each import is skipped when the module is missing.
PRELOAD = ("lerobot.policies.act.modeling_act", "lerobot.policies.smolvla.modeling_smolvla")


def _load(target: str):
    where, _, name = target.rpartition(":")
    if where.endswith(".py"):
        spec = importlib.util.spec_from_file_location("rollout_entry", where)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    return getattr(module, name)


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TARGET
    entry = _load(target)
    if target == DEFAULT_TARGET:
        for name in PRELOAD:
            try:
                importlib.import_module(name)
            except Exception:
                pass
    print(READY_LINE, flush=True)
    line = sys.stdin.readline()
    if not line.strip():
        return 0
    argv = json.loads(line)
    # lerobot's keyboard listener looks at stdin; give it the same non-terminal stdin as a plain run.
    sys.stdin = open(os.devnull)
    sys.argv = [str(a) for a in argv]
    result = entry()
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
