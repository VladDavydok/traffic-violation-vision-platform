import numpy as np
import pytest

from detector.plate_ocr import PlateRecognizer, plate_quality_score, score_plate_result


@pytest.fixture
def recognizer(monkeypatch):
    def blocked_import(name, *args, **kwargs):
        if name in {"easyocr", "pytesseract"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    real_import = __import__
    monkeypatch.setattr("builtins.__import__", blocked_import)
    return PlateRecognizer(debug=False)


def test_normalize_candidate_filters_noise_and_requires_digits(recognizer):
    assert recognizer._normalize_candidate(" ab-1234 cd ") == "AB1234CD"
    assert recognizer._normalize_candidate("ABCDEF") is None
    assert recognizer._normalize_candidate("12") is None


def test_bbox_iou(recognizer):
    assert recognizer._bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert recognizer._bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert recognizer._bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25 / 175)


def test_plate_quality_score_empty_and_textured_roi():
    assert plate_quality_score(None) == 0.0

    blank = np.zeros((20, 80, 3), dtype=np.uint8)
    textured = blank.copy()
    textured[:, ::2] = 255

    assert plate_quality_score(blank) >= 0.0
    assert plate_quality_score(textured) > plate_quality_score(blank)


def test_score_plate_result_uses_confidence_length_mix_and_quality():
    roi = np.zeros((40, 160, 3), dtype=np.uint8)
    roi[:, ::2] = 255

    assert score_plate_result(None, 0.9, roi) == -1.0
    score = score_plate_result("AB1234", 0.75, roi)
    assert score > 0.75
    assert score_plate_result("AB1234", None, None) > 0.35
