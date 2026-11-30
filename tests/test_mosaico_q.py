"""Aggregation logic against a fake client (offline), plus an integration test that needs the
local Mosaico stack on localhost:6726 and skips otherwise."""

from __future__ import annotations

import socket
from types import SimpleNamespace

import pytest

from brain.mosaico_q import MosaicoQueries, checkpoint_label, difficulty_from_evidence
from brain.registry import load_registry

SKILLS = load_registry()
REINDEER = SKILLS["pick_place_reindeer"]
SNOWMAN = SKILLS["pick_place_snowman"]


class FakeHandler:
    def __init__(self, duration_s: float, **meta) -> None:
        self.user_metadata = {"_lerobot_": {"episode": {"length": int(duration_s * 30), "tasks": ["t"]}}, **meta}
        self.timestamp_ns_min = 0
        self.timestamp_ns_max = int(duration_s * 1e9)


class FakeClient:
    def __init__(self, sequences: dict[str, FakeHandler]) -> None:
        self.sequences = sequences
        self.handler_calls = 0
        self.list_calls = 0

    def list_sequences(self):
        self.list_calls += 1
        return list(self.sequences) + ["other_team_episode_000000"]

    def sequence_handler(self, name):
        self.handler_calls += 1
        return self.sequences.get(name)

    def query(self, *_queries):
        items = [
            SimpleNamespace(sequence=SimpleNamespace(name=n))
            for n, h in self.sequences.items()
            if h.user_metadata.get("eval") is True
        ]
        return SimpleNamespace(items=items)

    def close(self):
        pass


def make(demo_durations, evals=(), clock=None):
    seqs = {f"{REINDEER.dataset}_episode_{i:06d}": FakeHandler(d) for i, d in enumerate(demo_durations)}
    for i, (ok, ckpt, when, attempt) in enumerate(evals):
        seqs[f"claudeo_bisio_eval_x_{i}_episode_000000"] = FakeHandler(
            15.0 + i, eval=True, skill=REINDEER.id, success=ok, checkpoint=ckpt, recorded_at=when, attempt=attempt
        )
    client = FakeClient(seqs)
    kwargs = {"clock": clock} if clock else {}
    return MosaicoQueries(client_factory=lambda: client, **kwargs), client


def test_demo_count_and_duration():
    q, _ = make([10, 12, 14, 16])
    assert q.run("demo_count", REINDEER)["demo_count"] == 4
    out = q.run("typical_duration", REINDEER)
    assert out["ok"] and out["source"] == "mosaico"
    assert (out["median_s"], out["mean_s"], out["min_s"], out["max_s"]) == (13.0, 13.0, 10.0, 16.0)


def test_other_skill_has_no_demos():
    q, _ = make([10, 12])
    out = q.run("typical_duration", SNOWMAN)
    assert out["ok"] and out["demo_count"] == 0 and "no demos" in out["summary"]


def test_overview_separates_demos_from_evals():
    q, _ = make([10, 20], [(True, "c1", "2026-11-27T10:00:00+01:00", 1)])
    out = q.run("overview", None)
    assert out["datasets"] == [{"dataset": REINDEER.dataset, "demos": 2}]
    assert out["eval_runs"] == 1


def test_no_evals_says_so():
    q, _ = make([10, 12, 14])
    assert "no eval runs yet" in q.run("last_run", REINDEER)["summary"]
    assert "no eval runs yet" in q.run("success_rate", REINDEER)["summary"]
    d = q.run("difficulty", REINDEER)
    assert "no eval runs yet" in d["notes"] and d["confidence"] == "low"


def test_success_rate_and_last_run():
    evals = [
        (True, "a", "2026-11-27T10:00:00+01:00", 1),
        (False, "a", "2026-11-27T11:00:00+01:00", 2),
        (True, "b", "2026-11-27T12:00:00+01:00", 1),
    ]
    q, _ = make([10, 12], evals)
    out = q.run("success_rate", REINDEER)
    assert (out["successes"], out["eval_runs"]) == (2, 3)
    assert out["per_checkpoint"]["a"]["success_rate"] == 0.5
    assert out["per_checkpoint"]["b"]["success_rate"] == 1.0
    last = q.run("last_run", REINDEER)["last_run"]
    assert last["checkpoint"] == "b" and last["success"] is True and last["duration_s"] == 17.0


def test_difficulty_rule():
    easy = difficulty_from_evidence("s", [10.0] * 30, [True] * 5, [1] * 5)
    assert easy["label"] == "easy" and easy["score"] == 0
    hard = difficulty_from_evidence("s", [5.0, 10.0, 20.0], [False, False, True], [3, 3, 1])
    assert hard["label"] == "hard"
    assert set(hard["points"]) == {"success_rate", "duration_cv", "demo_count", "retries"}
    none = difficulty_from_evidence("s", [], [], [])
    assert none["label"] is None


def test_unknown_query_and_missing_skill():
    q, _ = make([10])
    assert q.run("bogus", REINDEER)["ok"] is False
    assert q.run("demo_count", None)["ok"] is False


def test_cache_avoids_repeat_rpcs_and_ttl_expires():
    now = [0.0]
    q, client = make([10, 12], clock=lambda: now[0])
    q.run("typical_duration", REINDEER)
    calls = (client.list_calls, client.handler_calls)
    q.run("typical_duration", REINDEER)
    q.run("demo_count", REINDEER)  # from the name listing only
    assert (client.list_calls, client.handler_calls) == calls
    now[0] = 100.0
    q.run("demo_count", REINDEER)
    assert client.list_calls == calls[0] + 1
    assert client.handler_calls == calls[1]


def test_connection_failure_is_reported_not_raised():
    def boom():
        raise ConnectionError("down")

    out = MosaicoQueries(client_factory=boom).run("overview", None)
    assert out["ok"] is False and out["source"] == "mosaico" and "down" in out["error"]


def test_checkpoint_label_hides_paths():
    assert checkpoint_label("/home/u/mosaico/outputs/train/act_x/checkpoints/last/pretrained_model") == "act_x/checkpoints/last"
    assert checkpoint_label(None) == "unknown"


def _stack_up() -> bool:
    try:
        with socket.create_connection(("localhost", 6726), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _stack_up(), reason="local Mosaico not reachable on localhost:6726")
def test_integration_queries_return_ok():
    q = MosaicoQueries()
    try:
        for query in ("overview", "demo_count", "typical_duration", "last_run", "success_rate", "difficulty"):
            out = q.run(query, None if query == "overview" else REINDEER)
            assert out["ok"] is True and out["source"] == "mosaico", out
    finally:
        q.close()
