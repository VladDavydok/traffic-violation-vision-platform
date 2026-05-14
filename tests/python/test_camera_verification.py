import hashlib
import sqlite3

from detector.camera_verification import (
    compute_verification_hash,
    is_case_from_verified_camera,
    register_verified_camera,
    verify_case_file_integrity,
)


def prepare_db(path):
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE verified_cameras (
                camera_id TEXT PRIMARY KEY,
                verification_hash TEXT,
                is_active INTEGER,
                verified_at_utc TEXT,
                notes TEXT
            );
            CREATE TABLE violations (
                case_id TEXT PRIMARY KEY,
                camera_id TEXT,
                camera_identity_hash TEXT
            );
            """
        )


def test_compute_verification_hash_matches_split_key_contract():
    expected = hashlib.sha256(b"identity:dashboard").hexdigest()
    assert compute_verification_hash("identity", "dashboard") == expected


def test_verify_case_file_integrity():
    payload = b"evidence"
    digest = hashlib.sha256(payload).hexdigest()

    assert verify_case_file_integrity(digest, payload)
    assert not verify_case_file_integrity(digest, b"tampered")
    assert not verify_case_file_integrity(None, payload)


def test_register_and_check_verified_camera(tmp_path):
    db_path = tmp_path / "cases.sqlite"
    prepare_db(db_path)
    camera_identity_hash = "camera-identity"
    dashboard_key_part = "dashboard-secret"

    registered_hash = register_verified_camera(
        str(db_path),
        "cam-1",
        camera_identity_hash,
        dashboard_key_part,
        notes="test camera",
    )

    assert registered_hash == compute_verification_hash(camera_identity_hash, dashboard_key_part)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO violations (case_id, camera_id, camera_identity_hash) VALUES (?, ?, ?)",
            ("case-1", "cam-1", camera_identity_hash),
        )
        conn.execute(
            "INSERT INTO violations (case_id, camera_id, camera_identity_hash) VALUES (?, ?, ?)",
            ("case-2", "cam-2", camera_identity_hash),
        )

    assert is_case_from_verified_camera(str(db_path), "case-1", dashboard_key_part) == (True, "ok")
    assert is_case_from_verified_camera(str(db_path), "case-2", dashboard_key_part) == (
        False,
        "camera_not_verified",
    )
    assert is_case_from_verified_camera(str(db_path), "missing", dashboard_key_part) == (
        False,
        "case_not_found",
    )
