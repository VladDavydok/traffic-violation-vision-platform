import argparse
import base64
import csv
import hashlib
import hmac
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import requests


def percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_manifest_bytes(manifest: Dict) -> bytes:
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


def build_manifest(case_id: str, evidence: bytes, hmac_key: str) -> Dict:
    evidence_sha = sha256_hex(evidence)
    evidence_hmac = hmac.new(
        hmac_key.encode("utf-8"),
        evidence + f"{case_id}:{evidence_sha}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    manifest = {
        "case_id": case_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pending_review",
        "violation_type": "benchmark",
        "camera_id": "benchmark-camera",
        "camera_identity_hash": None,
        "camera_verification_method": None,
        "camera_attestation_hmac": None,
        "camera_attestation_alg": "hmac-sha256",
        "camera_attestation_key_env": None,
        "track_id": 1,
        "stable_light_state": None,
        "raw_light_state": None,
        "direction": "benchmark",
        "motion_angle_deg": None,
        "monitored_motion_lane": None,
        "crossing_point": {"x": 1, "y": 1},
        "stop_line": None,
        "bbox_xyxy": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
        "frame_size": {"width": 10, "height": 10},
        "geo": {"provider": "benchmark"},
        "plate_text": None,
        "plate_confidence": None,
        "plate_file": None,
        "evidence_file": "evidence.jpg",
        "evidence_sha256": evidence_sha,
        "evidence_hmac_sha256": evidence_hmac,
        "evidence_hmac_key_env": "benchmark",
        "evidence_video_file": None,
        "evidence_video_sha256": None,
        "evidence_video_fps": 0,
        "evidence_video_frame_count": 0,
    }
    manifest["manifest_sha256"] = sha256_hex(canonical_manifest_bytes(manifest))
    return manifest


def measure_clip_processing(clip_path: Path, max_frames: int) -> Dict:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {clip_path}")
    times_ms: List[float] = []
    frames = 0
    start = time.perf_counter()
    try:
        while frames < max_frames:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            encoded_ok, _encoded = cv2.imencode(".jpg", frame)
            if not encoded_ok:
                continue
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            frames += 1
    finally:
        cap.release()
    elapsed = time.perf_counter() - start
    return {
        "frames": frames,
        "average_fps": frames / elapsed if elapsed > 0 else 0.0,
        "frame_processing_ms_p50": percentile(times_ms, 50),
        "frame_processing_ms_p95": percentile(times_ms, 95),
    }


def measure_api_uploads(api_base_url: str, ingest_token: str, hmac_key: str, count: int) -> Dict:
    upload_ms: List[float] = []
    availability_ms: List[float] = []
    headers = {"X-Ingest-Token": ingest_token}
    evidence = b"benchmark evidence bytes"

    for index in range(count):
        case_id = f"benchmark_{int(time.time())}_{index}"
        manifest = build_manifest(case_id, evidence, hmac_key)
        t0 = time.perf_counter()
        upsert = requests.post(
            f"{api_base_url}/api/cases/upsert",
            headers=headers,
            json={"manifest": manifest, "case_dir": f"benchmark/{case_id}"},
            timeout=5,
        )
        upsert.raise_for_status()
        media = requests.post(
            f"{api_base_url}/api/cases/{case_id}/media",
            headers=headers,
            json={
                "files": [
                    {
                        "name": "evidence.jpg",
                        "sha256": manifest["evidence_sha256"],
                        "mime_type": "image/jpeg",
                        "content_b64": base64.b64encode(evidence).decode("ascii"),
                    }
                ]
            },
            timeout=10,
        )
        media.raise_for_status()
        upload_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        health = requests.get(f"{api_base_url}/api/health", timeout=5)
        health.raise_for_status()
        availability_ms.append((time.perf_counter() - t1) * 1000.0)

    return {
        "api_upload_ms_p50": percentile(upload_ms, 50),
        "api_upload_ms_p95": percentile(upload_ms, 95),
        "case_availability_ms_p50": percentile(availability_ms, 50),
        "case_availability_ms_p95": percentile(availability_ms, 95),
    }


def resource_usage() -> Dict:
    usage = {"cpu_percent": "not_measured", "gpu": "not_measured"}
    try:
        import psutil

        usage["cpu_percent"] = psutil.cpu_percent(interval=0.2)
    except Exception:
        pass
    return usage


def write_reports(reports_dir: Path, data: Dict) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "performance.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    with (reports_dir / "performance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in data.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    writer.writerow([f"{key}.{sub_key}", sub_value])
            else:
                writer.writerow([key, value])


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure detector-adjacent throughput and API upload timings.")
    parser.add_argument("--clip", default="", help="Optional video clip for decode/JPEG timing")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--api-base-url", default=os.getenv("DASHBOARD_API_URL", "").rstrip("/"))
    parser.add_argument("--ingest-token", default=os.getenv("DASHBOARD_TEST_INGEST_TOKEN", os.getenv("INGEST_SHARED_TOKEN", "ingest-dev-token")))
    parser.add_argument("--evidence-hmac-key", default=os.getenv("DASHBOARD_TEST_EVIDENCE_HMAC_KEY", os.getenv("EVIDENCE_HMAC_KEY", "evidence-dev-secret")))
    parser.add_argument("--api-upload-count", type=int, default=0)
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    results: Dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "average_fps": "not_measured",
        "frame_processing_ms_p50": "not_measured",
        "frame_processing_ms_p95": "not_measured",
        "api_upload_ms_p50": "not_measured",
        "api_upload_ms_p95": "not_measured",
        "case_availability_ms_p50": "not_measured",
        "case_availability_ms_p95": "not_measured",
        "resources": resource_usage(),
    }

    if args.clip:
        clip_metrics = measure_clip_processing(Path(args.clip), args.max_frames)
        results.update(clip_metrics)

    if args.api_base_url and args.api_upload_count > 0:
        results.update(
            measure_api_uploads(
                args.api_base_url,
                args.ingest_token,
                args.evidence_hmac_key,
                args.api_upload_count,
            )
        )

    write_reports(Path(args.reports_dir), results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
