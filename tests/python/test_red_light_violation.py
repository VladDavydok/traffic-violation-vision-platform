import numpy as np

from detector.red_light_violation import (
    SCENE_STILLNESS_RELEASE_FRAMES,
    SCENE_STILLNESS_REQUIRED_FRAMES,
    SceneStabilityState,
    crossed_stop_line,
    get_monitored_motion_lane,
    point_side_of_line,
    update_scene_stability,
)


def test_point_side_of_line_changes_sign_across_horizontal_line():
    p1 = (0, 10)
    p2 = (20, 10)

    assert point_side_of_line((5, 20), p1, p2) > 0
    assert point_side_of_line((5, 0), p1, p2) < 0
    assert point_side_of_line((5, 10), p1, p2) == 0.0


def test_crossed_stop_line_requires_margin_and_direction():
    assert crossed_stop_line(12.0, -12.0, approach_sign=1.0, margin=6.0)
    assert not crossed_stop_line(5.0, -12.0, approach_sign=1.0, margin=6.0)
    assert not crossed_stop_line(-12.0, 12.0, approach_sign=1.0, margin=6.0)
    assert crossed_stop_line(-12.0, 12.0, approach_sign=-1.0, margin=6.0)


def test_get_monitored_motion_lane_boundaries():
    assert get_monitored_motion_lane(None) is None
    assert get_monitored_motion_lane(220.0) == "AWAY_NEAR_LEFT"
    assert get_monitored_motion_lane(260.0) == "AWAY_MAIN"
    assert get_monitored_motion_lane(320.0) == "AWAY_NEAR_RIGHT"
    assert get_monitored_motion_lane(90.0) is None


def test_update_scene_stability_still_then_moving_frames():
    state = SceneStabilityState()
    still = np.full((120, 160, 3), 80, dtype=np.uint8)

    stopped = False
    for _ in range(SCENE_STILLNESS_REQUIRED_FRAMES + 1):
        stopped, mean_diff, changed_ratio = update_scene_stability(still, state)

    assert stopped is True
    assert mean_diff <= 4.0
    assert changed_ratio <= 0.03

    moving_a = still.copy()
    moving_a[:, :80] = 0
    moving_b = still.copy()
    moving_b[:, 80:] = 255
    for frame in [moving_a, moving_b, moving_a][:SCENE_STILLNESS_RELEASE_FRAMES]:
        stopped, _, _ = update_scene_stability(frame, state)

    assert stopped is False
