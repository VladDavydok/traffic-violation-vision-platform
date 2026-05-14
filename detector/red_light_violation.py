import os
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


# Motion-angle intervals (degrees in screen coordinates):
# 0 -> right, 90 -> down, 180 -> left, 270 -> up.
MONITORED_MOTION_INTERVALS = [
    ("AWAY_NEAR_LEFT", 210.0, 246.0),
    ("AWAY_MAIN", 246.0, 292.0),
    ("AWAY_NEAR_RIGHT", 300.0, 340.0),    
]

# Crossing threshold in signed distance-to-line space.
STOP_LINE_MARGIN = 6.0

# Stop-line update policy.
STOP_LINE_MODE = "auto"  # "manual" or "auto"
AUTO_STOP_LINE_UPDATE_EVERY = 4
AUTO_STOP_LINE_SMOOTH_ALPHA = 0.35
AUTO_STOP_LINE_MAX_MISSES = 20

# Bottom-priority band for stop-line placement.
STOP_LINE_BASE_Y_RATIO = 0.78
STOP_LINE_MIN_Y_RATIO = 0.66
STOP_LINE_MAX_Y_RATIO = 0.88
APPROACH_OFFSET_RATIO = 0.07

# Crosswalk estimation in the lower part of the image.
CROSSWALK_SEARCH_TOP_RATIO = 0.52
CROSSWALK_SEARCH_BOTTOM_RATIO = 0.91
CROSSWALK_MIN_WHITE_RATIO = 0.055
CROSSWALK_CLUSTER_MAX_GAP = 6
CROSSWALK_STOP_OFFSET_PX = 36
CROSSWALK_TARGET_Y_RATIO = 0.74
CROSSWALK_REJECT_BOTTOM_RATIO = 0.90

# Main traffic-light detection parameters.
TRAFFIC_LIGHT_CONF_DRAW = 0.38
TRAFFIC_LIGHT_CONF_STATE = 0.42
TRAFFIC_LIGHT_MIN_ASPECT = 0.90
TRAFFIC_LIGHT_MAX_ASPECT = 9.0
TRAFFIC_LIGHT_MAX_WIDTH_RATIO = 0.08
TRAFFIC_LIGHT_MAX_HEIGHT_RATIO = 0.34
TRAFFIC_LIGHT_MAX_Y_RATIO = 0.84
MAIN_TL_ROI_ENABLED = True
MAIN_TL_X_MIN_RATIO = 0.34
MAIN_TL_X_MAX_RATIO = 0.86
MAIN_TL_Y_MIN_RATIO = 0.12
MAIN_TL_Y_MAX_RATIO = 0.66
MAIN_TL_DYNAMIC_X_HALF_WIDTH_RATIO = 0.36
MAIN_TL_MAIN_SCORE_MIN = 0.46
MAIN_TL_VOTE_TOPK = 3
TL_COLOR_MIN_SCORE = 0.018
TL_DRAW_NON_MAIN = False
TL_DRAW_MIN_CONF = 0.40
TL_YELLOW_CENTER_RATIO = 1.18
TL_MIN_LIT_TOTAL_RATIO = 0.009

# Temporal stabilizer for raw TL states.
LIGHT_STATE_WINDOW = 12
LIGHT_MIN_VOTES = 7
LIGHT_UNKNOWN_TIMEOUT_FRAMES = 45
LIGHT_YELLOW_EXTRA_VOTES = 2

# Scene stillness detector (used as proxy "bus is stopped").
SCENE_STILLNESS_SIZE = (320, 180)
SCENE_STILLNESS_PIXEL_DIFF_THRESHOLD = 10
SCENE_STILLNESS_MEAN_DIFF_MAX = 4.0
SCENE_STILLNESS_CHANGED_RATIO_MAX = 0.030
SCENE_STILLNESS_REQUIRED_FRAMES = 7
SCENE_STILLNESS_RELEASE_FRAMES = 3
SCENE_STILLNESS_BLEND_ALPHA = 0.35


@dataclass
class StopLineEstimate:
    p1: Tuple[int, int]
    p2: Tuple[int, int]
    approach_point: Tuple[int, int]
    source: str = "bottom-default"
    misses: int = 0


@dataclass
class SceneStabilityState:
    prev_gray_small: Optional[np.ndarray] = None
    is_stopped: bool = False
    stable_frames: int = 0
    unstable_frames: int = 0
    mean_diff: float = 0.0
    changed_ratio: float = 1.0


def angle_in_interval(angle_deg: float, start_deg: float, end_deg: float) -> bool:
    if start_deg <= end_deg:
        return start_deg <= angle_deg <= end_deg
    return angle_deg >= start_deg or angle_deg <= end_deg


def get_monitored_motion_lane(angle_deg: Optional[float]) -> Optional[str]:
    if angle_deg is None:
        return None
    for lane_name, start_deg, end_deg in MONITORED_MOTION_INTERVALS:
        if angle_in_interval(angle_deg, start_deg, end_deg):
            return lane_name
    return None


def monitored_motion_intervals_label() -> str:
    return ",".join(
        f"{name}:{int(start)}-{int(end)}"
        for name, start, end in MONITORED_MOTION_INTERVALS
    )


def make_light_state_window() -> Deque[str]:
    return deque(maxlen=LIGHT_STATE_WINDOW)


def point_side_of_line(
    point: Tuple[int, int], p1: Tuple[int, int], p2: Tuple[int, int]
) -> float:
    px, py = int(point[0]), int(point[1])
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    return float((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1))


def crossed_stop_line(
    previous_side: float, current_side: float, approach_sign: float, margin: float
) -> bool:
    prev = previous_side * approach_sign
    curr = current_side * approach_sign
    return prev > margin and curr < -margin


def update_scene_stability(
    frame: np.ndarray,
    state: SceneStabilityState,
) -> Tuple[bool, float, float]:
    frame_small = cv2.resize(frame, SCENE_STILLNESS_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    if state.prev_gray_small is None:
        state.prev_gray_small = gray
        state.is_stopped = False
        state.mean_diff = 255.0
        state.changed_ratio = 1.0
        return state.is_stopped, state.mean_diff, state.changed_ratio

    diff = cv2.absdiff(gray, state.prev_gray_small)
    mean_diff = float(np.mean(diff))
    changed_ratio = float(
        np.count_nonzero(diff > SCENE_STILLNESS_PIXEL_DIFF_THRESHOLD) / float(diff.size)
    )
    state.mean_diff = mean_diff
    state.changed_ratio = changed_ratio

    currently_still = (
        mean_diff <= SCENE_STILLNESS_MEAN_DIFF_MAX
        and changed_ratio <= SCENE_STILLNESS_CHANGED_RATIO_MAX
    )

    if currently_still:
        state.stable_frames += 1
        state.unstable_frames = 0
    else:
        state.unstable_frames += 1
        state.stable_frames = 0

    if state.stable_frames >= SCENE_STILLNESS_REQUIRED_FRAMES:
        state.is_stopped = True
    elif state.unstable_frames >= SCENE_STILLNESS_RELEASE_FRAMES:
        state.is_stopped = False

    state.prev_gray_small = cv2.addWeighted(
        state.prev_gray_small,
        1.0 - SCENE_STILLNESS_BLEND_ALPHA,
        gray,
        SCENE_STILLNESS_BLEND_ALPHA,
        0.0,
    )
    return state.is_stopped, state.mean_diff, state.changed_ratio


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _full_width_line(frame_shape: Tuple[int, int, int], y: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    frame_h, frame_w = frame_shape[:2]
    y = _clamp(y, 0, frame_h - 1)
    return (0, y), (frame_w - 1, y)


def _bottom_band(frame_h: int) -> Tuple[int, int]:
    min_y = int(round(frame_h * STOP_LINE_MIN_Y_RATIO))
    max_y = int(round(frame_h * STOP_LINE_MAX_Y_RATIO))
    min_y = _clamp(min_y, 0, frame_h - 1)
    max_y = _clamp(max(max_y, min_y), 0, frame_h - 1)
    return min_y, max_y


def _default_stop_line_y(frame_h: int) -> int:
    min_y, max_y = _bottom_band(frame_h)
    base = int(round(frame_h * STOP_LINE_BASE_Y_RATIO))
    return _clamp(base, min_y, max_y)


def _approach_point(frame_shape: Tuple[int, int, int], line_y: int) -> Tuple[int, int]:
    frame_h, frame_w = frame_shape[:2]
    return (
        frame_w // 2,
        _clamp(line_y + int(round(frame_h * APPROACH_OFFSET_RATIO)), 0, frame_h - 1),
    )


def _estimate_crosswalk_top(frame: np.ndarray) -> Optional[int]:
    frame_h, frame_w = frame.shape[:2]
    y_top = int(frame_h * CROSSWALK_SEARCH_TOP_RATIO)
    y_bottom = int(frame_h * CROSSWALK_SEARCH_BOTTOM_RATIO)
    if y_bottom <= y_top:
        return None

    roi = frame[y_top:y_bottom, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    white = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        -8,
    )
    white = cv2.morphologyEx(
        white,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (19, 3)),
        iterations=1,
    )
    white = cv2.morphologyEx(
        white,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)),
        iterations=1,
    )

    row_ratio = np.count_nonzero(white, axis=1).astype(np.float32) / float(max(1, frame_w))
    smooth = np.convolve(row_ratio, np.ones(9, dtype=np.float32) / 9.0, mode="same")
    candidates = np.where(smooth >= CROSSWALK_MIN_WHITE_RATIO)[0]
    if candidates.size == 0:
        return None

    groups = []
    start = int(candidates[0])
    prev = int(candidates[0])
    for row in candidates[1:]:
        row = int(row)
        if row - prev <= CROSSWALK_CLUSTER_MAX_GAP:
            prev = row
            continue
        groups.append((start, prev))
        start = row
        prev = row
    groups.append((start, prev))
    if not groups:
        return None

    target_y = frame_h * CROSSWALK_TARGET_Y_RATIO
    reject_bottom_y = frame_h * CROSSWALK_REJECT_BOTTOM_RATIO
    best_row = None
    best_score = -1.0

    for group_start, group_end in groups:
        abs_start = y_top + int(group_start)
        abs_end = y_top + int(group_end)
        if abs_start >= reject_bottom_y:
            continue

        segment = smooth[group_start : group_end + 1]
        peak = float(np.max(segment)) if segment.size > 0 else 0.0
        span = max(1, group_end - group_start + 1)
        span_score = min(1.0, float(span) / 16.0)
        dist = abs(float(abs_start) - target_y)
        dist_score = max(0.0, 1.0 - dist / max(1.0, frame_h * 0.24))
        score = 1.35 * peak + 0.55 * dist_score + 0.30 * span_score
        if score > best_score:
            best_score = score
            best_row = abs_start

    if best_row is None:
        # Fallback: pick the top-most valid group rather than near-camera one.
        valid_rows = [y_top + int(s) for s, _ in groups if (y_top + int(s)) < reject_bottom_y]
        if not valid_rows:
            return None
        best_row = min(valid_rows)

    return int(best_row)


def _estimate_stop_line_hough(frame: np.ndarray) -> Optional[int]:
    """Detect a painted stop-line using Hough line transform.

    Looks for a single strong horizontal white stripe in the valid band
    (STOP_LINE_MIN_Y_RATIO – STOP_LINE_MAX_Y_RATIO).  This complements the
    crosswalk-based estimator: crosswalk detection finds the *top* of a
    zebra crossing, while Hough detection finds the painted stop line itself
    (which may appear as one wide white rectangle).

    Returns the absolute Y coordinate of the detected line, or None.
    """
    frame_h, frame_w = frame.shape[:2]
    min_y, max_y = _bottom_band(frame_h)
    roi = frame[min_y:max_y, :]

    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Threshold for bright road markings (white paint)
    _, white = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    # Horizontal morphology: merge gaps along a row, suppress vertical noise
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel_h)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel_v)

    edges = cv2.Canny(white, 30, 100)
    min_len = int(frame_w * 0.35)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=int(min_len * 0.6),
        minLineLength=min_len,
        maxLineGap=int(frame_w * 0.06),
    )
    if lines is None:
        return None

    best_y      = None
    best_length = 0
    for seg in lines:
        x1, y1, x2, y2 = [int(value) for value in seg[0]]
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
        if angle > 8.0:          # must be nearly horizontal
            continue
        length = abs(x2 - x1)
        if length > best_length:
            best_length = length
            best_y = ((y1 + y2) // 2) + min_y   # back to absolute frame coords

    if best_y is None or best_length < min_len:
        return None
    return int(best_y)


def initial_stop_line_for_frame(frame_shape: Tuple[int, int, int]) -> StopLineEstimate:
    frame_h = frame_shape[0]
    line_y = _default_stop_line_y(frame_h)
    p1, p2 = _full_width_line(frame_shape, line_y)
    return StopLineEstimate(
        p1=p1,
        p2=p2,
        approach_point=_approach_point(frame_shape, line_y),
        source="bottom-default",
        misses=0,
    )


def maybe_update_stop_line(
    frame: np.ndarray,
    frame_idx: int,
    stop_line: StopLineEstimate,
) -> StopLineEstimate:
    frame_h = frame.shape[0]
    current_y = int(round((stop_line.p1[1] + stop_line.p2[1]) / 2.0))
    min_y, max_y = _bottom_band(frame_h)
    current_y = _clamp(current_y, min_y, max_y)

    if STOP_LINE_MODE != "auto" or frame_idx % AUTO_STOP_LINE_UPDATE_EVERY != 0:
        p1, p2 = _full_width_line(frame.shape, current_y)
        stop_line.p1 = p1
        stop_line.p2 = p2
        stop_line.approach_point = _approach_point(frame.shape, current_y)
        return stop_line

    base_y   = _default_stop_line_y(frame_h)
    source   = "auto-bottom-base"
    target_y = base_y

    # Priority 1 — Hough: finds the actual painted stop-line marking directly
    hough_y = _estimate_stop_line_hough(frame)
    # Priority 2 — crosswalk: finds the top of a zebra crossing stripe cluster
    crosswalk_top = _estimate_crosswalk_top(frame) if hough_y is None else None

    if hough_y is not None:
        target_y = _clamp(hough_y, min_y, max_y)
        stop_line.misses = 0
        source = "auto-hough"
    elif crosswalk_top is not None:
        target_y = _clamp(crosswalk_top - CROSSWALK_STOP_OFFSET_PX, min_y, max_y)
        stop_line.misses = 0
        source = "auto-bottom-crosswalk"
    else:
        stop_line.misses += 1
        if stop_line.misses >= AUTO_STOP_LINE_MAX_MISSES:
            source = "auto-bottom-fallback"

    new_y = int(round(current_y * (1.0 - AUTO_STOP_LINE_SMOOTH_ALPHA) + target_y * AUTO_STOP_LINE_SMOOTH_ALPHA))
    new_y = _clamp(new_y, min_y, max_y)
    p1, p2 = _full_width_line(frame.shape, new_y)

    stop_line.p1 = p1
    stop_line.p2 = p2
    stop_line.approach_point = _approach_point(frame.shape, new_y)
    stop_line.source = source
    return stop_line


def _clip_bbox(
    x1: int, y1: int, x2: int, y2: int, frame_shape: Tuple[int, int, int]
) -> Tuple[int, int, int, int]:
    frame_h, frame_w = frame_shape[:2]
    return (
        max(0, min(x1, frame_w - 1)),
        max(0, min(y1, frame_h - 1)),
        max(0, min(x2, frame_w)),
        max(0, min(y2, frame_h)),
    )


def get_traffic_light_color(crop_img: np.ndarray) -> str:
    if crop_img is None or crop_img.size == 0:
        return "UNKNOWN"

    base_h, base_w = crop_img.shape[:2]
    if base_h < 15 or base_w < 8:
        return "UNKNOWN"

    # Focus on the center column of the traffic-light box to reduce side-pole noise.
    x_margin = max(1, int(base_w * 0.16))
    y_margin = max(0, int(base_h * 0.03))
    y_hi = max(y_margin + 1, base_h - y_margin)
    x_hi = max(x_margin + 1, base_w - x_margin)
    roi = crop_img[y_margin:y_hi, x_margin:x_hi]
    if roi.size == 0:
        roi = crop_img

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hsv = cv2.GaussianBlur(hsv, (3, 3), 0)

    red_mask_1 = cv2.inRange(hsv, (0, 110, 135), (12, 255, 255))
    red_mask_2 = cv2.inRange(hsv, (168, 110, 135), (180, 255, 255))
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)
    yellow_mask = cv2.inRange(hsv, (16, 125, 155), (36, 255, 255))
    green_mask = cv2.inRange(hsv, (38, 95, 120), (95, 255, 255))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    def band_ratios(mask: np.ndarray) -> Tuple[float, float, float, float]:
        h, w = mask.shape[:2]
        if h < 3 or w < 3:
            return 0.0, 0.0, 0.0, 0.0
        third = max(1, h // 3)
        top = float(np.count_nonzero(mask[0:third, :])) / float(max(1, third * w))
        mid = float(np.count_nonzero(mask[third : 2 * third, :])) / float(max(1, third * w))
        bot = float(np.count_nonzero(mask[2 * third : h, :])) / float(max(1, (h - 2 * third) * w))
        total = float(np.count_nonzero(mask)) / float(max(1, h * w))
        return top, mid, bot, total

    # Primary decision: which vertical lamp segment is active.
    # Carla red/yellow hues can be close, so segment position (top/middle/bottom)
    # is more stable than color alone.
    lit_mask = cv2.bitwise_or(cv2.bitwise_or(red_mask, yellow_mask), green_mask)
    lt, lm, lb, ltot = band_ratios(lit_mask)
    if ltot < TL_MIN_LIT_TOTAL_RATIO:
        return "UNKNOWN"

    lamp_bands = [lt, lm, lb]
    dominant_band_idx = int(np.argmax(lamp_bands))
    dominant_band_score = float(lamp_bands[dominant_band_idx])
    second_band_score = float(sorted(lamp_bands)[-2])
    if (
        ltot >= 0.010
        and dominant_band_score >= 0.012
        and dominant_band_score >= (second_band_score * 1.10)
    ):
        if dominant_band_idx == 0:
            return "RED"
        if dominant_band_idx == 1:
            return "YELLOW"
        return "GREEN"

    rt, rm, rb, rtot = band_ratios(red_mask)
    yt, ym, yb, ytot = band_ratios(yellow_mask)
    gt, gm, gb, gtot = band_ratios(green_mask)

    red_score = (1.25 * rtot) + (1.10 * rt) + (0.45 * rm) - (0.25 * rb)
    yellow_score = (1.00 * ytot) + (1.55 * ym) + (0.25 * yt) + (0.25 * yb)
    green_score = (1.25 * gtot) + (1.10 * gb) + (0.45 * gm) - (0.25 * gt)

    if dominant_band_idx == 0:
        red_score *= 1.15
    elif dominant_band_idx == 1:
        yellow_score *= 1.20
    else:
        green_score *= 1.15

    # Yellow must be concentrated in center lamp, not spread by warm fog/reflections.
    if ym < TL_YELLOW_CENTER_RATIO * max(yt, yb, 1e-6):
        yellow_score *= 0.35

    scores = {
        "RED": red_score,
        "YELLOW": yellow_score,
        "GREEN": green_score,
    }
    winner, winner_score = max(scores.items(), key=lambda item: item[1])
    if winner_score >= TL_COLOR_MIN_SCORE:
        return winner

    # Fallback: brightness-only heuristic for very low saturation weather/fog.
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = thresh.shape[:2]
    if h < 15:
        return "UNKNOWN"
    third = max(1, h // 3)
    top_bright = cv2.countNonZero(thresh[0:third, :])
    mid_bright = cv2.countNonZero(thresh[third : 2 * third, :])
    bot_bright = cv2.countNonZero(thresh[2 * third : h, :])
    max_bright = max(top_bright, mid_bright, bot_bright)
    if max_bright < max(10, int(0.015 * h * w)):
        return "UNKNOWN"
    if max_bright == top_bright:
        return "RED"
    if max_bright == mid_bright:
        return "YELLOW"
    return "GREEN"


def main_lane_spatial_score(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    frame_shape: Tuple[int, int, int],
    stop_line: Optional[StopLineEstimate] = None,
) -> float:
    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    scores = []

    if MAIN_TL_ROI_ENABLED:
        roi_center_x = frame_w * (MAIN_TL_X_MIN_RATIO + MAIN_TL_X_MAX_RATIO) * 0.5
        roi_half_w = frame_w * max(0.05, (MAIN_TL_X_MAX_RATIO - MAIN_TL_X_MIN_RATIO) * 0.5)
        roi_center_y = frame_h * (MAIN_TL_Y_MIN_RATIO + MAIN_TL_Y_MAX_RATIO) * 0.5
        roi_half_h = frame_h * max(0.05, (MAIN_TL_Y_MAX_RATIO - MAIN_TL_Y_MIN_RATIO) * 0.5)
        x_score = max(0.0, 1.0 - (abs(center_x - roi_center_x) / max(1.0, roi_half_w)))
        y_score = max(0.0, 1.0 - (abs(center_y - roi_center_y) / max(1.0, roi_half_h)))
        scores.append((0.55 * x_score) + (0.45 * y_score))

    if stop_line is not None:
        line_center_x = (stop_line.p1[0] + stop_line.p2[0]) / 2.0
        line_y = (stop_line.p1[1] + stop_line.p2[1]) / 2.0
        half_width = frame_w * MAIN_TL_DYNAMIC_X_HALF_WIDTH_RATIO
        x_score = max(0.0, 1.0 - (abs(center_x - line_center_x) / max(1.0, half_width)))
        # Main TL should be visually above the stop-line.
        y_score = max(0.0, min(1.0, (line_y - center_y) / max(1.0, line_y)))
        above_bonus = 1.0 if center_y < (line_y - 8.0) else 0.0
        scores.append((0.55 * x_score) + (0.35 * y_score) + (0.10 * above_bonus))

    if not scores:
        return 0.0
    return float(max(scores))


def is_main_lane_traffic_light_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    frame_shape: Tuple[int, int, int],
    stop_line: Optional[StopLineEstimate] = None,
) -> bool:
    score = main_lane_spatial_score(x1, y1, x2, y2, frame_shape, stop_line=stop_line)
    return score >= MAIN_TL_MAIN_SCORE_MIN


def is_valid_traffic_light_box(
    x1: int, y1: int, x2: int, y2: int, frame_shape: Tuple[int, int, int]
) -> bool:
    frame_h, frame_w = frame_shape[:2]
    width = x2 - x1
    height = y2 - y1
    if width < 4 or height < 8:
        return False
    if y1 > int(frame_h * TRAFFIC_LIGHT_MAX_Y_RATIO):
        return False
    if width > int(frame_w * TRAFFIC_LIGHT_MAX_WIDTH_RATIO):
        return False
    if height > int(frame_h * TRAFFIC_LIGHT_MAX_HEIGHT_RATIO):
        return False
    aspect = height / float(max(1, width))
    if aspect < TRAFFIC_LIGHT_MIN_ASPECT or aspect > TRAFFIC_LIGHT_MAX_ASPECT:
        return False
    return True


# ── ONNX Traffic Light Classifier ────────────────────────────────────────────
# Trained with collect_dataset.py + train_traffic_light_classifier.ipynb.
# Input: full BGR frame → crop top 55 % → resize 224×224 → ImageNet normalise.
# Output: one of ["GREEN", "RED", "YELLOW"] (alphabetical — ImageFolder order).

_TL_ONNX_MODEL_PATH = os.path.join(os.path.dirname(__file__), "traffic_light_classifier.onnx")
_TL_ONNX_UPPER_CROP = 0.55
_TL_ONNX_INPUT_SIZE = 224
_TL_ONNX_CLASSES    = ["GREEN", "RED", "YELLOW"]
_TL_ONNX_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_TL_ONNX_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
_tl_ort_session = None


def _get_tl_ort_session():
    global _tl_ort_session
    if _tl_ort_session is not None:
        return _tl_ort_session
    try:
        import onnxruntime as ort  # optional dependency
        # Only pass providers that are actually available on this machine
        # (avoids UserWarning when onnxruntime-gpu is not installed).
        available  = set(ort.get_available_providers())
        providers  = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                      if p in available]
        _tl_ort_session = ort.InferenceSession(_TL_ONNX_MODEL_PATH, providers=providers)
        ep = providers[0] if providers else "unknown"
        print(f"[TL-ONNX] Loaded  {_TL_ONNX_MODEL_PATH}  (EP: {ep})")
    except Exception as exc:
        print(f"[TL-ONNX] Model unavailable ({exc}) — falling back to HSV classifier")
        _tl_ort_session = False  # sentinel: don't retry
    return _tl_ort_session


def is_tl_onnx_ready() -> bool:
    """Return True if the ONNX TL classifier loaded successfully.

    Triggers lazy initialisation on first call so the caller does not need to
    know about the internal session variable.
    """
    sess = _get_tl_ort_session()
    return sess is not None and sess is not False


def _classify_frame_traffic_light(frame: np.ndarray) -> str:
    """Return main TL color for this frame using the ONNX classifier.

    Falls back to "UNKNOWN" if the model file is missing or onnxruntime is
    not installed — in that case detect_main_traffic_light() will use the
    legacy per-crop HSV path instead.
    """
    sess = _get_tl_ort_session()
    if not sess:
        return "UNKNOWN"

    h      = frame.shape[0]
    crop   = frame[:int(h * _TL_ONNX_UPPER_CROP), :, :]
    img    = cv2.resize(crop, (_TL_ONNX_INPUT_SIZE, _TL_ONNX_INPUT_SIZE))
    img    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img    = (img - _TL_ONNX_MEAN) / _TL_ONNX_STD
    img    = img.transpose(2, 0, 1)[np.newaxis]          # → 1×3×H×W
    logits = sess.run(["logits"], {"input": img})[0][0]  # shape (3,)
    return _TL_ONNX_CLASSES[int(np.argmax(logits))]


def detect_main_traffic_light(
    frame: np.ndarray,
    boxes,
    stop_line: Optional[StopLineEstimate] = None,
    allow_onnx: bool = True,
) -> Tuple[str, list]:
    # ── 1. Classify the main TL color from the full frame via ONNX ───────
    # _classify_frame_traffic_light() returns "UNKNOWN" only when the model
    # file is missing or onnxruntime is not installed; in that case the old
    # HSV path below picks up the raw_state from the best YOLO candidate.
    # allow_onnx=False forces the HSV fallback (e.g. bus not yet stationary).
    raw_state    = _classify_frame_traffic_light(frame) if allow_onnx else "UNKNOWN"
    onnx_ok      = raw_state != "UNKNOWN"

    # ── 2. Collect YOLO TL boxes for the visual overlay ──────────────────
    # Per-box HSV colour is kept only for the on-screen box labels.
    # It no longer drives the violation decision.
    traffic_lights = []
    frame_h, frame_w = frame.shape[:2]
    frame_area = float(max(1, frame_h * frame_w))
    candidates = []

    for box in boxes:
        if int(box.cls[0]) != 9:
            continue
        confidence = float(box.conf[0])
        if confidence < TRAFFIC_LIGHT_CONF_DRAW:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1, x2, y2 = _clip_bbox(x1, y1, x2, y2, frame.shape)
        if x2 <= x1 or y2 <= y1:
            continue
        if not is_valid_traffic_light_box(x1, y1, x2, y2, frame.shape):
            continue

        crop  = frame[y1:y2, x1:x2]
        state = get_traffic_light_color(crop)          # display label only
        area  = (x2 - x1) * (y2 - y1)
        lane_score = main_lane_spatial_score(x1, y1, x2, y2, frame.shape, stop_line=stop_line)
        candidates.append(
            {
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "state": state,
                "confidence": confidence,
                "area": area,
                "lane_score": lane_score,
            }
        )

    # ── 3. Select the "main" box (highest rank) for the overlay highlight ─
    # When ONNX is active this index is cosmetic only (highlight in HUD).
    # When ONNX is unavailable the best-ranked box also sets raw_state.
    main_idx   = -1
    best_rank  = -1.0
    for idx, item in enumerate(candidates):
        if item["state"] == "UNKNOWN" or item["confidence"] < TRAFFIC_LIGHT_CONF_STATE:
            continue
        lane_score = float(item["lane_score"])
        if lane_score < MAIN_TL_MAIN_SCORE_MIN:
            continue
        area_norm = min(1.0, float(item["area"]) / max(1.0, frame_area * 0.0025))
        rank = (1.65 * lane_score) + (0.75 * float(item["confidence"])) + (0.20 * area_norm)
        if rank > best_rank:
            best_rank = rank
            main_idx  = idx

    if not onnx_ok:
        # Fallback: ONNX unavailable — use HSV result from best YOLO candidate
        if main_idx >= 0:
            raw_state = str(candidates[main_idx]["state"])
        else:
            fallback_idx  = -1
            fallback_rank = -1.0
            for idx, item in enumerate(candidates):
                if item["state"] == "UNKNOWN" or item["confidence"] < TRAFFIC_LIGHT_CONF_STATE:
                    continue
                lane_score = float(item["lane_score"])
                if lane_score < (MAIN_TL_MAIN_SCORE_MIN * 0.78):
                    continue
                area_norm = min(1.0, float(item["area"]) / max(1.0, frame_area * 0.0025))
                rank = (1.25 * lane_score) + (0.65 * float(item["confidence"])) + (0.18 * area_norm)
                if rank > fallback_rank:
                    fallback_rank = rank
                    fallback_idx  = idx
            if fallback_idx >= 0:
                raw_state = str(candidates[fallback_idx]["state"])

    for idx, item in enumerate(candidates):
        traffic_lights.append(
            (
                int(item["x1"]),
                int(item["y1"]),
                int(item["x2"]),
                int(item["y2"]),
                str(item["state"]),
                float(item["confidence"]),
                idx == main_idx,
            )
        )

    return raw_state, traffic_lights


def update_stable_light_state(
    raw_state: str,
    light_state_window: Deque[str],
    stable_state: str,
    unknown_streak: int,
) -> Tuple[str, int]:
    light_state_window.append(raw_state)
    unknown_streak = unknown_streak + 1 if raw_state == "UNKNOWN" else 0

    votes = Counter(state for state in light_state_window if state != "UNKNOWN")
    if votes:
        winner, count = votes.most_common(1)[0]
        required_votes = min(LIGHT_MIN_VOTES, max(1, len(light_state_window) // 2 + 1))
        if winner == "YELLOW":
            required_votes = min(
                len(light_state_window),
                required_votes + LIGHT_YELLOW_EXTRA_VOTES,
            )
        if count >= required_votes:
            stable_state = winner

    if unknown_streak >= LIGHT_UNKNOWN_TIMEOUT_FRAMES:
        stable_state = "UNKNOWN"

    return stable_state, unknown_streak


def draw_scene_guides(
    frame: np.ndarray,
    stable_light_state: str,
    stop_line: StopLineEstimate,
) -> None:
    if stable_light_state == "RED":
        line_color = (0, 0, 255)      # red    (BGR)
    elif stable_light_state == "YELLOW":
        line_color = (0, 200, 255)    # yellow (BGR)
    else:
        line_color = (0, 255, 0)      # green  (BGR)
    cv2.line(frame, stop_line.p1, stop_line.p2, line_color, 3)
    cv2.putText(
        frame,
        f"STOP LINE [{stop_line.source}]",
        (stop_line.p1[0], max(25, stop_line.p1[1] - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        line_color,
        2,
    )


def draw_traffic_light_boxes(frame: np.ndarray, tl_boxes: list) -> None:
    for x1, y1, x2, y2, state, confidence, is_main_lane in tl_boxes:
        if confidence < TL_DRAW_MIN_CONF:
            continue
        if not TL_DRAW_NON_MAIN and not is_main_lane:
            continue
        color = (
            (0, 0, 255)
            if state == "RED"
            else (0, 255, 255)
            if state == "YELLOW"
            else (0, 255, 0)
            if state == "GREEN"
            else (128, 128, 128)
        )
        thickness = 3 if is_main_lane else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            frame,
            f"{state} {confidence:.2f}{' M' if is_main_lane else ''}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
