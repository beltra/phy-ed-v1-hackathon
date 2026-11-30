from brain.home_watch import HomeWatch

HOME = [0.0, -100.0, 95.0, 70.0, 0.0, 2.0]


def feed(watch, poses, fps=30):
    for i, pose in enumerate(poses):
        if watch.update(i / fps, pose):
            return i / fps
    return None


def test_waits_at_rest_until_the_arm_has_left():
    assert feed(HomeWatch(), [HOME] * 300) is None


def test_fires_after_the_arm_returns_and_holds():
    away = [[60.0, -40.0, 30.0, 70.0, 0.0, 40.0]] * 150
    back = [[3.0, -97.0, 92.0, 72.0, 1.0, 30.0]] * 60
    fired = feed(HomeWatch(), [HOME] * 30 + away + back)
    assert fired is not None and 6.0 <= fired <= 6.0 + 0.8


def test_gripper_is_ignored_and_passing_near_home_does_not_fire():
    away = [[60.0, -40.0, 30.0, 70.0, 0.0, 40.0]] * 150
    brief = [[5.0, -95.0, 90.0, 70.0, 0.0, 80.0]] * 10  # 0.33 s near home, then off again
    assert feed(HomeWatch(), [HOME] * 30 + away + brief + away) is None
