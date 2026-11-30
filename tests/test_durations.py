from brain.registry import DURATION_MAX_S, DURATION_MIN_S, duration_from_demos, load_registry, with_demo_durations


class FakeMosaico:
    def __init__(self, by_skill):
        self.by_skill = by_skill

    def run(self, query, skill):
        assert query == "typical_duration"
        r = self.by_skill.get(skill.id)
        if isinstance(r, Exception):
            raise r
        return r or {"demo_count": 0, "summary": f"no demos for {skill.id}"}


def test_duration_is_slowest_demo_plus_margin_rounded_up():
    assert duration_from_demos(20.87) == 23.0
    assert duration_from_demos(1.0) == DURATION_MIN_S
    assert duration_from_demos(100.0) == DURATION_MAX_S


def test_skills_with_demos_take_mosaico_durations_others_keep_yaml():
    skills = load_registry()
    yaml_santa = skills["pick_place_santa"].duration_s
    report = with_demo_durations(skills, FakeMosaico({
        "pick_place_reindeer": {"demo_count": 32, "max_s": 30.0, "median_s": 15.0},
        "pick_place_snowman": RuntimeError("unreachable"),
    }))
    assert skills["pick_place_reindeer"].duration_s == 33.0
    assert skills["pick_place_reindeer"].duration_source == "mosaico"
    assert skills["pick_place_santa"].duration_s == yaml_santa
    assert skills["pick_place_santa"].duration_source == "skills.yaml"
    assert report["pick_place_snowman"]["source"] == "skills.yaml"
    assert "unreachable" in report["pick_place_snowman"]["reason"]


def test_skills_yaml_duration_is_a_floor():
    skills = load_registry()
    floor = skills["pick_place_snowman"].duration_s
    report = with_demo_durations(skills, FakeMosaico({
        "pick_place_snowman": {"demo_count": 79, "max_s": 10.0, "median_s": 8.0},
    }))
    assert skills["pick_place_snowman"].duration_s == floor
    assert report["pick_place_snowman"]["source"] == "skills.yaml (above mosaico)"
