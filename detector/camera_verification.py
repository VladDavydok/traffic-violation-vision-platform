import hashlib
import sqlite3
from datetime import datetime, timezone
from typing import Optional, Tuple


def compute_verification_hash(camera_identity_hash: str, dashboard_key_part: str) -> str:
    payload = f"{camera_identity_hash}:{dashboard_key_part}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def register_verified_camera(
    db_path: str,
    camera_id: str,
    camera_identity_hash: str,
    dashboard_key_part: str,
    notes: str = "",
) -> str:
    verification_hash = compute_verification_hash(camera_identity_hash, dashboard_key_part)
    verified_at_utc = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path, timeout=20) as conn:
        conn.execute(
            """
            INSERT INTO verified_cameras (
                camera_id, verification_hash, is_active, verified_at_utc, notes
            )
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                verification_hash=excluded.verification_hash,
                is_active=1,
                verified_at_utc=excluded.verified_at_utc,
                notes=excluded.notes;
            """,
            (camera_id, verification_hash, verified_at_utc, notes),
        )
        conn.commit()

    return verification_hash


def is_case_from_verified_camera(
    db_path: str, case_id: str, dashboard_key_part: str
) -> Tuple[bool, str]:
    with sqlite3.connect(db_path, timeout=20) as conn:
        row = conn.execute(
            """
            SELECT camera_id, camera_identity_hash
            FROM violations
            WHERE case_id = ?;
            """,
            (case_id,),
        ).fetchone()
        if row is None:
            return False, "case_not_found"

        camera_id, camera_identity_hash = row
        if not camera_id or not camera_identity_hash:
            return False, "missing_camera_identity"

        expected_hash = compute_verification_hash(camera_identity_hash, dashboard_key_part)
        verified_row = conn.execute(
            """
            SELECT 1
            FROM verified_cameras
            WHERE camera_id = ?
              AND verification_hash = ?
              AND is_active = 1;
            """,
            (camera_id, expected_hash),
        ).fetchone()

    if verified_row is None:
        return False, "camera_not_verified"
    return True, "ok"


def verify_case_file_integrity(
    evidence_sha256: Optional[str], evidence_bytes: bytes
) -> bool:
    if not evidence_sha256:
        return False
    return hashlib.sha256(evidence_bytes).hexdigest() == evidence_sha256
