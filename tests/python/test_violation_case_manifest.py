import hashlib
import hmac
import json

import numpy as np

from detector import violation_detector_client as client


class FakeSocket:
    def __init__(self, parts):
        self.parts = parts

    def recv_multipart(self):
        return self.parts


class DummyPlateRecognizer:
    def recognize(self, vehicle_crop):
        roi = np.full((24, 96, 3), 220, dtype=np.uint8)
        return "AB1234CD", 0.91, roi


def test_env_helpers(monkeypatch):
    monkeypatch.setenv("TEST_INT", "42")
    monkeypatch.setenv("TEST_FLOAT", "3.5")
    monkeypatch.setenv("TEST_BOOL", "yes")
    monkeypatch.setenv("TEST_BAD", "not-a-number")

    assert client._env_int("TEST_INT", 1) == 42
    assert client._env_int("TEST_BAD", 7) == 7
    assert client._env_float("TEST_FLOAT", 1.0) == 3.5
    assert client._env_float("TEST_BAD", 2.0) == 2.0
    assert client._env_bool("TEST_BOOL", False) is True
    assert client._env_bool("TEST_BAD", True) is True


def test_recv_stream_message_with_and_without_metadata():
    frame_bytes, meta = client.recv_stream_message(
        FakeSocket([b"frame", json.dumps({"frame_id": 12}).encode("utf-8")])
    )
    assert frame_bytes == b"frame"
    assert meta == {"frame_id": 12}

    frame_bytes, meta = client.recv_stream_message(FakeSocket([b"frame", b"not-json"]))
    assert frame_bytes == b"frame"
    assert meta is None


def test_save_violation_case_writes_manifest_with_hash_and_hmac(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "CASES_DIR", str(tmp_path))
    monkeypatch.setattr(client, "EVIDENCE_HMAC_KEY", "unit-test-evidence-key")
    monkeypatch.setattr(client, "EVIDENCE_HMAC_KEY_ID", "unit-test-key")
    monkeypatch.setattr(client, "CAMERA_ID", "unit-test-camera")
    monkeypatch.setattr(client, "CAMERA_KEY_PART", "")

    frame = np.full((120, 180, 3), 90, dtype=np.uint8)
    case_dir = tmp_path / "case-unit"
    manifest_path = case_dir / "manifest.json"
    case_dir.mkdir()

    case_id, plate_text, _, _ = client.save_violation_case(
        frame=frame,
        track_id=7,
        bbox=(20, 30, 120, 100),
        direction="away",
        motion_angle_deg=270.0,
        monitored_motion_lane="AWAY_MAIN",
        plate_recognizer=DummyPlateRecognizer(),
        evidence_point=(70, 100),
        violation_type="red_light",
        violation_label="RED LIGHT",
        case_id="case-unit",
        case_dir=str(case_dir),
        manifest_path=str(manifest_path),
    )

    assert case_id == "case-unit"
    assert plate_text == "AB1234CD"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence_bytes = (case_dir / manifest["evidence_file"]).read_bytes()
    evidence_sha256 = hashlib.sha256(evidence_bytes).hexdigest()
    expected_hmac = hmac.new(
        b"unit-test-evidence-key",
        evidence_bytes + b"case-unit:" + evidence_sha256.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    assert manifest["case_id"] == "case-unit"
    assert manifest["violation_type"] == "red_light"
    assert manifest["evidence_sha256"] == evidence_sha256
    assert manifest["evidence_hmac_sha256"] == expected_hmac
    assert manifest["manifest_sha256"]
