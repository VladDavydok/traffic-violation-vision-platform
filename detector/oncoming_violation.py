from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


# Motion-angle intervals for vehicles moving toward the camera
# in screen coordinates (0 -> right, 90 -> down).
ONCOMING_MOTION_INTERVALS = [
    ("TOWARD_NEAR_LEFT", 38.0, 78.0),
    ("TOWARD_MAIN", 78.0, 118.0),
    ("TOWARD_NEAR_RIGHT", 118.0, 152.0),
]

# Center-line search / smoothing.
CENTER_LINE_UPDATE_EVERY = 3
CENTER_LINE_SMOOTH_ALPHA = 0.30
CENTER_LINE_MAX_MISSES = 18

# Search only the road area where the double yellow center line is expected.
CENTER_LINE_SEARCH_TOP_RATIO = 0.32
CENTER_LINE_SEARCH_BOTTOM_RATIO = 0.99
CENTER_LINE_SEARCH_LEFT_RATIO = 0.02
CENTER_LINE_SEARCH_RIGHT_RATIO = 0.84

# Yellow mask thresholds for Carla-like road markings.
CENTER_LINE_H_MIN = 12
CENTER_LINE_H_MAX = 48
CENTER_LINE_S_MIN = 55
CENTER_LINE_V_MIN = 85

# Fitted-line quality thresholds.
CENTER_LINE_MIN_COMPONENT_AREA = 60
CENTER_LINE_MIN_ROW_PIXELS = 4
CENTER_LINE_MIN_BAND_WIDTH_PX = 5
CENTER_LINE_MAX_ROW_SPREAD_RATIO = 0.14
CENTER_LINE_MIN_ROW_SAMPLES = 22
CENTER_LINE_MIN_VERTICAL_SPAN_RATIO = 0.16
CENTER_LINE_MAX_FIT_ERROR_PX = 20.0
CENTER_LINE_RIGHT_MARGIN_PX = 10.0
CENTER_LINE_DRAW_EXTEND_TOP_RATIO = 0.28
CENTER_LINE_DRAW_EXTEND_BOTTOM_RATIO = 0.08
CENTER_LINE_DRAW_EXTEND_TOP_MAX_PX = 180
CENTER_LINE_DRAW_EXTEND_BOTTOM_MAX_PX = 80

# Candidate confirmation for oncoming-lane violations.
ONCOMING_CONFIRM_FRAMES = 4
ONCOMING_MIN_BBOX_AREA = 9000
ONCOMING_MIN_BOTTOM_Y_RATIO = 0.36


@dataclass
class CenterLineEstimate:
    # p1 is the upper point, p2 is the lower point.
    p1: Tuple[int, int]
    p2: Tuple[int, int]
    left_p1: Tuple[int, int]
    left_p2: Tuple[int, int]
    right_p1: Tuple[int, int]
    right_p2: Tuple[int, int]
    source: str = "double-yellow"
    misses: int = 0


def angle_in_interval(angle_deg: float, start_deg: float, end_deg: float) -> bool:
    if start_deg <= end_deg:
        return start_deg <= angle_deg <= end_deg
    return angle_deg >= start_deg or angle_deg <= end_deg


def get_oncoming_motion_lane(angle_deg: Optional[float]) -> Optional[str]:
    if angle_deg is None:
        return None
    for lane_name, start_deg, end_deg in ONCOMING_MOTION_INTERVALS:
        if angle_in_interval(angle_deg, start_deg, end_deg):
            return lane_name
    return None


def oncoming_motion_intervals_label() -> str:
    return ",".join(
        f"{name}:{int(start)}-{int(end)}"
        for name, start, end in ONCOMING_MOTION_INTERVALS
    )


def center_line_x_at_y(center_line: CenterLineEstimate, y: int) -> float:
    x1, y1 = int(center_line.p1[0]), int(center_line.p1[1])
    x2, y2 = int(center_line.p2[0]), int(center_line.p2[1])
    if y2 == y1:
        return float(x1 + x2) * 0.5
    t = (float(y) - float(y1)) / float(y2 - y1)
    return float(x1) + t * float(x2 - x1)


def center_line_signed_offset_px(
    point: Tuple[int, int], center_line: CenterLineEstimate
) -> float:
    return float(point[0]) - center_line_x_at_y(center_line, point[1])


def is_point_on_right_side_of_center_line(
    point: Tuple[int, int],
    center_line: Optional[CenterLineEstimate],
    margin_px: float = 0.0,
) -> bool:
    if center_line is None:
        return False
    return center_line_signed_offset_px(point, center_line) >= float(margin_px)


def draw_center_line_guides(
    frame: np.ndarray,
    center_line: CenterLineEstimate,
) -> None:
    lane_color = (0, 215, 255)
    center_color = (40, 255, 255)
    left_p1, left_p2 = _extend_segment_for_draw(
        center_line.left_p1, center_line.left_p2, frame.shape
    )
    right_p1, right_p2 = _extend_segment_for_draw(
        center_line.right_p1, center_line.right_p2, frame.shape
    )
    center_p1, center_p2 = _extend_segment_for_draw(
        center_line.p1, center_line.p2, frame.shape
    )
    cv2.line(frame, left_p1, left_p2, lane_color, 3)
    cv2.line(frame, right_p1, right_p2, lane_color, 3)
    cv2.line(frame, center_p1, center_p2, center_color, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"DOUBLE SOLID [{center_line.source}]",
        (center_line.p1[0], max(28, center_line.p1[1] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        lane_color,
        2,
    )


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _extend_segment_for_draw(
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    frame_shape: Tuple[int, int, int],
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    frame_h, frame_w = frame_shape[:2]
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return p1, p2

    ux = dx / length
    uy = dy / length
    extend_top = min(
        float(CENTER_LINE_DRAW_EXTEND_TOP_MAX_PX),
        max(24.0, length * CENTER_LINE_DRAW_EXTEND_TOP_RATIO),
    )
    extend_bottom = min(
        float(CENTER_LINE_DRAW_EXTEND_BOTTOM_MAX_PX),
        max(12.0, length * CENTER_LINE_DRAW_EXTEND_BOTTOM_RATIO),
    )

    out_p1 = (
        _clamp(int(round(float(p1[0]) - ux * extend_top)), 0, frame_w - 1),
        _clamp(int(round(float(p1[1]) - uy * extend_top)), 0, frame_h - 1),
    )
    out_p2 = (
        _clamp(int(round(float(p2[0]) + ux * extend_bottom)), 0, frame_w - 1),
        _clamp(int(round(float(p2[1]) + uy * extend_bottom)), 0, frame_h - 1),
    )
    return out_p1, out_p2


def _smooth_point(
    previous: Tuple[int, int],
    current: Tuple[int, int],
    alpha: float,
) -> Tuple[int, int]:
    return (
        int(round((1.0 - alpha) * float(previous[0]) + alpha * float(current[0]))),
        int(round((1.0 - alpha) * float(previous[1]) + alpha * float(current[1]))),
    )


def _estimate_double_yellow_center_line(
    frame: np.ndarray,
) -> Optional[CenterLineEstimate]:
    frame_h, frame_w = frame.shape[:2]
    y1 = _clamp(int(round(frame_h * CENTER_LINE_SEARCH_TOP_RATIO)), 0, frame_h - 1)
    y2 = _clamp(int(round(frame_h * CENTER_LINE_SEARCH_BOTTOM_RATIO)), y1 + 1, frame_h)
    x1 = _clamp(int(round(frame_w * CENTER_LINE_SEARCH_LEFT_RATIO)), 0, frame_w - 1)
    x2 = _clamp(int(round(frame_w * CENTER_LINE_SEARCH_RIGHT_RATIO)), x1 + 1, frame_w)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(
        hsv,
        (CENTER_LINE_H_MIN, CENTER_LINE_S_MIN, CENTER_LINE_V_MIN),
        (CENTER_LINE_H_MAX, 255, 255),
    )
    yellow_mask = cv2.morphologyEx(
        yellow_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        iterations=1,
    )
    yellow_mask = cv2.morphologyEx(
        yellow_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    min_area = max(
        CENTER_LINE_MIN_COMPONENT_AREA,
        int(round(float(frame_h * frame_w) * 0.00002)),
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        yellow_mask, connectivity=8
    )
    filtered = np.zeros_like(yellow_mask)
    roi_h, roi_w = yellow_mask.shape[:2]
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        filtered[labels == idx] = 255

    sample_rows = []
    sample_lefts = []
    sample_rights = []
    sample_cols = []
    max_row_spread = max(12, int(round(float(roi_w) * CENTER_LINE_MAX_ROW_SPREAD_RATIO)))

    for row_idx in range(roi_h):
        xs = np.flatnonzero(filtered[row_idx] > 0)
        if xs.size < CENTER_LINE_MIN_ROW_PIXELS:
            continue
        spread = int(xs[-1] - xs[0])
        if spread < CENTER_LINE_MIN_BAND_WIDTH_PX or spread > max_row_spread:
            continue
        left_x = float(xs[0]) + float(x1)
        right_x = float(xs[-1]) + float(x1)
        sample_rows.append(float(row_idx + y1))
        sample_lefts.append(left_x)
        sample_rights.append(right_x)
        sample_cols.append((left_x + right_x) * 0.5)

    if len(sample_rows) < CENTER_LINE_MIN_ROW_SAMPLES:
        return None

    y_span = float(max(sample_rows) - min(sample_rows))
    if y_span < float(frame_h) * CENTER_LINE_MIN_VERTICAL_SPAN_RATIO:
        return None

    ys = np.asarray(sample_rows, dtype=np.float32)
    left_xs = np.asarray(sample_lefts, dtype=np.float32)
    right_xs = np.asarray(sample_rights, dtype=np.float32)
    xs = np.asarray(sample_cols, dtype=np.float32)
    center_slope, center_intercept = np.polyfit(ys, xs, 1)
    left_slope, left_intercept = np.polyfit(ys, left_xs, 1)
    right_slope, right_intercept = np.polyfit(ys, right_xs, 1)
    pred_center_xs = center_slope * ys + center_intercept
    pred_left_xs = left_slope * ys + left_intercept
    pred_right_xs = right_slope * ys + right_intercept
    fit_error = float(
        (
            np.mean(np.abs(pred_center_xs - xs))
            + np.mean(np.abs(pred_left_xs - left_xs))
            + np.mean(np.abs(pred_right_xs - right_xs))
        )
        / 3.0
    )
    if fit_error > CENTER_LINE_MAX_FIT_ERROR_PX:
        return None

    top_y = int(round(float(np.min(ys))))
    bottom_y = int(round(float(np.max(ys))))
    top_x = _clamp(
        int(round(float(center_slope) * top_y + float(center_intercept))), 0, frame_w - 1
    )
    bottom_x = _clamp(
        int(round(float(center_slope) * bottom_y + float(center_intercept))), 0, frame_w - 1
    )
    left_top_x = _clamp(
        int(round(float(left_slope) * top_y + float(left_intercept))), 0, frame_w - 1
    )
    left_bottom_x = _clamp(
        int(round(float(left_slope) * bottom_y + float(left_intercept))), 0, frame_w - 1
    )
    right_top_x = _clamp(
        int(round(float(right_slope) * top_y + float(right_intercept))), 0, frame_w - 1
    )
    right_bottom_x = _clamp(
        int(round(float(right_slope) * bottom_y + float(right_intercept))), 0, frame_w - 1
    )
    if bottom_y <= top_y:
        return None

    return CenterLineEstimate(
        p1=(top_x, top_y),
        p2=(bottom_x, bottom_y),
        left_p1=(left_top_x, top_y),
        left_p2=(left_bottom_x, bottom_y),
        right_p1=(right_top_x, top_y),
        right_p2=(right_bottom_x, bottom_y),
        source="double-yellow-band",
        misses=0,
    )


def maybe_update_center_line(
    frame: np.ndarray,
    frame_idx: int,
    center_line: Optional[CenterLineEstimate],
) -> Optional[CenterLineEstimate]:
    should_refresh = center_line is None or frame_idx % CENTER_LINE_UPDATE_EVERY == 0
    if not should_refresh:
        return center_line

    estimated = _estimate_double_yellow_center_line(frame)
    if estimated is None:
        if center_line is None:
            return None
        center_line.misses += 1
        if center_line.misses > CENTER_LINE_MAX_MISSES:
            return None
        return center_line

    if center_line is None:
        return estimated

    return CenterLineEstimate(
        p1=_smooth_point(center_line.p1, estimated.p1, CENTER_LINE_SMOOTH_ALPHA),
        p2=_smooth_point(center_line.p2, estimated.p2, CENTER_LINE_SMOOTH_ALPHA),
        left_p1=_smooth_point(
            center_line.left_p1, estimated.left_p1, CENTER_LINE_SMOOTH_ALPHA
        ),
        left_p2=_smooth_point(
            center_line.left_p2, estimated.left_p2, CENTER_LINE_SMOOTH_ALPHA
        ),
        right_p1=_smooth_point(
            center_line.right_p1, estimated.right_p1, CENTER_LINE_SMOOTH_ALPHA
        ),
        right_p2=_smooth_point(
            center_line.right_p2, estimated.right_p2, CENTER_LINE_SMOOTH_ALPHA
        ),
        source=estimated.source,
        misses=0,
    )
