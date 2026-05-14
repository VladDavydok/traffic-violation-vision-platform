import cv2
import numpy as np

from detector.oncoming_violation import (
    CenterLineEstimate,
    angle_in_interval,
    center_line_signed_offset_px,
    center_line_x_at_y,
    get_oncoming_motion_lane,
    is_point_on_right_side_of_center_line,
    maybe_update_center_line,
)


def make_center_line():
    return CenterLineEstimate(
        p1=(100, 0),
        p2=(200, 100),
        left_p1=(92, 0),
        left_p2=(192, 100),
        right_p1=(108, 0),
        right_p2=(208, 100),
    )


def test_angle_in_interval_supports_wraparound():
    assert angle_in_interval(350.0, 340.0, 20.0)
    assert angle_in_interval(10.0, 340.0, 20.0)
    assert not angle_in_interval(90.0, 340.0, 20.0)


def test_get_oncoming_motion_lane_boundaries():
    assert get_oncoming_motion_lane(None) is None
    assert get_oncoming_motion_lane(50.0) == "TOWARD_NEAR_LEFT"
    assert get_oncoming_motion_lane(90.0) == "TOWARD_MAIN"
    assert get_oncoming_motion_lane(140.0) == "TOWARD_NEAR_RIGHT"
    assert get_oncoming_motion_lane(250.0) is None


def test_center_line_geometry_helpers():
    line = make_center_line()

    assert center_line_x_at_y(line, 50) == 150.0
    assert center_line_signed_offset_px((170, 50), line) == 20.0
    assert center_line_signed_offset_px((130, 50), line) == -20.0
    assert is_point_on_right_side_of_center_line((170, 50), line, margin_px=10.0)
    assert not is_point_on_right_side_of_center_line((155, 50), line, margin_px=10.0)
    assert not is_point_on_right_side_of_center_line((170, 50), None)


def test_maybe_update_center_line_detects_synthetic_double_yellow():
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    frame[:] = (35, 35, 35)
    cv2.line(frame, (180, 110), (220, 350), (0, 220, 255), 6)
    cv2.line(frame, (205, 110), (245, 350), (0, 220, 255), 6)

    center_line = maybe_update_center_line(frame, frame_idx=0, center_line=None)

    assert center_line is not None
    assert center_line.source == "double-yellow-band"
    assert 180 <= center_line.p1[0] <= 230
    assert 210 <= center_line.p2[0] <= 250
