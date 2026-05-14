import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from datetime import datetime, timezone

import pytest
import requests


pytestmark = pytest.mark.integration


API_BASE_URL = os.getenv("DASHBOARD_API_URL", "http://127.0.0.1:8081").rstrip("/")
ADMIN_USERNAME = os.getenv(
    "DASHBOARD_TEST_ADMIN_USERNAME",
    os.getenv("BOOTSTRAP_ADMIN_USERNAME", "admin"),
)
ADMIN_PASSWORD = os.getenv(
    "DASHBOARD_TEST_ADMIN_PASSWORD",
    os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "admin123"),
)
INGEST_TOKEN = os.getenv(
    "DASHBOARD_TEST_INGEST_TOKEN",
    os.getenv("REMOTE_INGEST_SHARED_TOKEN", os.getenv("INGEST_SHARED_TOKEN", "ingest-dev-token")),
)
EVIDENCE_HMAC_KEY = os.getenv(
    "DASHBOARD_TEST_EVIDENCE_HMAC_KEY",
    os.getenv("EVIDENCE_HMAC_KEY", "evidence-dev-secret"),
)
DASHBOARD_KEY_PART = os.getenv(
    "DASHBOARD_TEST_KEY_PART",
    os.getenv("DASHBOARD_KEY_PART", "dashboard-secret-part"),
)


def wait_for_api():
    last_error = None
    for _ in range(20):
        try:
            response = requests.get(f"{API_BASE_URL}/api/health", timeout=2)
            if response.status_code == 200:
                return
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(0.5)
    pytest.skip(f"dashboard API is not available at {API_BASE_URL}: {last_error}")


@pytest.fixture(scope="session", autouse=True)
def api_available():
    wait_for_api()


@pytest.fixture()
def session():
    s = requests.Session()
    yield s
    s.close()


@pytest.fixture()
def admin_session(session):
    response = session.post(
        f"{API_BASE_URL}/api/auth/login",
        json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD},
        timeout=5,
    )
    assert response.status_code == 200, response.text
    token = response.json()["token"]
    session.headers.update({"Authorization": f"Bearer {token}"})
    return session


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_manifest_bytes(manifest):
    def normalize_for_js(value):
        if isinstance(value, list):
            return [normalize_for_js(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize_for_js(item) for key, item in value.items()}
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    payload = {
        key: value
        for key, value in manifest.items()
        if key not in {"camera_attestation_hmac", "manifest_sha256"}
    }
    payload = normalize_for_js(payload)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def build_manifest(case_id, evidence_bytes, *, status="pending_review", camera_id=None):
    evidence_sha256 = sha256_hex(evidence_bytes)
    evidence_hmac = hmac.new(
        EVIDENCE_HMAC_KEY.encode("utf-8"),
        evidence_bytes + f"{case_id}:{evidence_sha256}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    camera_identity_hash = (
        hashlib.sha256(f"{camera_id}:test-camera-key-part".encode("utf-8")).hexdigest()
        if camera_id
        else None
    )
    manifest = {
        "case_id": case_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "violation_type": "red_light",
        "camera_id": camera_id,
        "camera_identity_hash": camera_identity_hash,
        "camera_verification_method": "sha256(camera_identity_hash + dashboard_key_part)",
        "camera_attestation_hmac": None,
        "camera_attestation_alg": "hmac-sha256",
        "camera_attestation_key_env": None,
        "track_id": 101,
        "stable_light_state": "RED",
        "raw_light_state": "RED",
        "direction": "away",
        "motion_angle_deg": 270.0,
        "monitored_motion_lane": "AWAY_MAIN",
        "crossing_point": {"x": 80, "y": 120},
        "stop_line": {"p1": {"x": 0, "y": 100}, "p2": {"x": 320, "y": 100}, "source": "test"},
        "bbox_xyxy": {"x1": 50, "y1": 50, "x2": 120, "y2": 130},
        "frame_size": {"width": 320, "height": 180},
        "geo": {"provider": "test", "lat": None, "lon": None},
        "plate_text": "AB1234CD",
        "plate_confidence": 0.92,
        "plate_file": None,
        "evidence_file": "evidence.jpg",
        "evidence_sha256": evidence_sha256,
        "evidence_hmac_sha256": evidence_hmac,
        "evidence_hmac_key_env": "test",
        "evidence_video_file": None,
        "evidence_video_sha256": None,
        "evidence_video_fps": 30,
        "evidence_video_frame_count": 0,
    }
    manifest["manifest_sha256"] = sha256_hex(canonical_manifest_bytes(manifest))
    return manifest


def ingest_headers():
    return {"X-Ingest-Token": INGEST_TOKEN}


def upsert_case(manifest):
    response = requests.post(
        f"{API_BASE_URL}/api/cases/upsert",
        headers=ingest_headers(),
        json={"manifest": manifest, "case_dir": f"tests/{manifest['case_id']}"},
        timeout=5,
    )
    assert response.status_code == 200, response.text
    return response.json()


def upload_media(case_id, evidence_bytes, sha256=None):
    payload = {
        "files": [
            {
                "name": "evidence.jpg",
                "sha256": sha256 or sha256_hex(evidence_bytes),
                "mime_type": "image/jpeg",
                "content_b64": base64.b64encode(evidence_bytes).decode("ascii"),
            }
        ]
    }
    return requests.post(
        f"{API_BASE_URL}/api/cases/{case_id}/media",
        headers=ingest_headers(),
        json=payload,
        timeout=5,
    )


def test_dashboard_api_case_review_reingest_and_media_integrity(admin_session):
    case_id = f"pytest_{uuid.uuid4().hex}"
    evidence_bytes = b"synthetic evidence image bytes for integration test"
    manifest = build_manifest(case_id, evidence_bytes)

    unauthenticated = requests.get(f"{API_BASE_URL}/api/cases", timeout=5)
    assert unauthenticated.status_code == 401

    upsert_case(manifest)

    media_response = upload_media(case_id, evidence_bytes)
    assert media_response.status_code == 200, media_response.text
    assert media_response.json()["saved"][0]["sha256"] == manifest["evidence_sha256"]

    list_response = admin_session.get(f"{API_BASE_URL}/api/cases?limit=2000", timeout=5)
    assert list_response.status_code == 200, list_response.text
    items = list_response.json()["items"]
    item = next((row for row in items if row["case_id"] == case_id), None)
    assert item is not None
    assert item["status"] == "pending_review"

    review_response = admin_session.patch(
        f"{API_BASE_URL}/api/cases/{case_id}/review",
        json={
            "decision": "confirm",
            "plate_text_manual": "AA0001BB",
            "review_note": "pytest integration confirmation",
        },
        timeout=5,
    )
    assert review_response.status_code == 200, review_response.text
    assert review_response.json()["item"]["status"] == "confirmed"
    assert review_response.json()["item"]["plate_text_effective"] == "AA0001BB"

    upsert_case(build_manifest(case_id, evidence_bytes, status="pending_review"))
    detail_response = admin_session.get(f"{API_BASE_URL}/api/cases/{case_id}", timeout=5)
    assert detail_response.status_code == 200, detail_response.text
    assert detail_response.json()["status"] == "confirmed"

    tampered_response = upload_media(case_id, b"tampered bytes", sha256=manifest["evidence_sha256"])
    assert tampered_response.status_code == 422
    assert "mismatch" in tampered_response.text


def test_camera_verification_endpoints(admin_session):
    camera_id = f"pytest-camera-{uuid.uuid4().hex[:8]}"
    camera_identity_hash = hashlib.sha256(f"{camera_id}:test-camera-key-part".encode("utf-8")).hexdigest()
    expected_hash = hashlib.sha256(f"{camera_identity_hash}:{DASHBOARD_KEY_PART}".encode("utf-8")).hexdigest()

    register_response = admin_session.post(
        f"{API_BASE_URL}/api/cameras/register",
        json={
            "camera_id": camera_id,
            "camera_identity_hash": camera_identity_hash,
            "notes": "pytest integration camera",
        },
        timeout=5,
    )
    assert register_response.status_code == 200, register_response.text
    assert register_response.json()["verification_hash"] == expected_hash

    list_response = admin_session.get(f"{API_BASE_URL}/api/cameras", timeout=5)
    assert list_response.status_code == 200, list_response.text
    assert any(row["camera_id"] == camera_id for row in list_response.json()["items"])
