import os
import cv2
import zmq
import json
import hmac
import hashlib
import base64
import math
import time
import urllib.error
import urllib.request
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

try:
    import supervision as sv
    _SV_AVAILABLE = True
except ImportError:
    _SV_AVAILABLE = False

try:
    from .plate_ocr import PlateRecognizer, score_plate_result
    from .oncoming_violation import (
        CENTER_LINE_RIGHT_MARGIN_PX,
        ONCOMING_CONFIRM_FRAMES,
        ONCOMING_MIN_BBOX_AREA,
        ONCOMING_MIN_BOTTOM_Y_RATIO,
        CenterLineEstimate,
        center_line_signed_offset_px,
        draw_center_line_guides,
        get_oncoming_motion_lane,
        maybe_update_center_line,
        oncoming_motion_intervals_label,
    )
    from .red_light_violation import (
        STOP_LINE_MARGIN,
        StopLineEstimate,
        crossed_stop_line,
        detect_main_traffic_light,
        draw_scene_guides,
        draw_traffic_light_boxes,
        get_monitored_motion_lane,
        initial_stop_line_for_frame,
        is_tl_onnx_ready,
        make_light_state_window,
        maybe_update_stop_line,
        monitored_motion_intervals_label,
        point_side_of_line,
        update_scene_stability,
        update_stable_light_state,
        SceneStabilityState,
    )
except ImportError:
    from plate_ocr import PlateRecognizer, score_plate_result
    from oncoming_violation import (
        CENTER_LINE_RIGHT_MARGIN_PX,
        ONCOMING_CONFIRM_FRAMES,
        ONCOMING_MIN_BBOX_AREA,
        ONCOMING_MIN_BOTTOM_Y_RATIO,
        CenterLineEstimate,
        center_line_signed_offset_px,
        draw_center_line_guides,
        get_oncoming_motion_lane,
        maybe_update_center_line,
        oncoming_motion_intervals_label,
    )
    from red_light_violation import (
        STOP_LINE_MARGIN,
        StopLineEstimate,
        crossed_stop_line,
        detect_main_traffic_light,
        draw_scene_guides,
        draw_traffic_light_boxes,
        get_monitored_motion_lane,
        initial_stop_line_for_frame,
        is_tl_onnx_ready,
        make_light_state_window,
        maybe_update_stop_line,
        monitored_motion_intervals_label,
        point_side_of_line,
        update_scene_stability,
        update_stable_light_state,
        SceneStabilityState,
    )


def _load_env_file(env_path: str) -> None:
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as file_obj:
            for raw_line in file_obj:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                if len(value) >= 2 and (
                    (value.startswith('"') and value.endswith('"'))
                    or (value.startswith("'") and value.endswith("'"))
                ):
                    value = value[1:-1]
                os.environ.setdefault(key, value)
    except Exception as exc:
        print(f"[ENV] Failed to load {env_path}: {exc}")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None else str(value)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except Exception:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_load_env_file(
    os.getenv("DETECTOR_ENV_FILE", os.path.join(PROJECT_ROOT, ".env.detector"))
)

# ================= CONFIG =================
EDGE_NODE_IP = _env_str("EDGE_NODE_IP", "192.168.31.69")
EDGE_NODE_PORT = _env_int("EDGE_NODE_PORT", 5555)
ZMQ_SUB_ADDRESS = _env_str("ZMQ_SUB_ADDRESS", f"tcp://{EDGE_NODE_IP}:{EDGE_NODE_PORT}")

TARGET_CLASSES = [2, 5, 7, 9]  # COCO: car, bus, truck, traffic light
VEHICLE_ONLY_CLASSES = [2, 5, 7]
VEHICLE_CLASS_IDS = {2, 5, 7}

# Motion-angle intervals (degrees in screen coords, 0 deg -> right, 90 deg -> down).
# We monitor only vehicles moving away from the camera (same direction as our lane).
MOTION_MIN_HISTORY_POINTS = 6
MOTION_WINDOW_POINTS = 10
MOTION_MIN_DISPLACEMENT_PX = 10.0
QUICK_MOTION_MIN_DISPLACEMENT_PX = 3.0
LATE_CROSS_GRACE_PX = 150.0
LATE_CROSS_MAX_HISTORY_POINTS = 6

TRACK_HISTORY_LEN = 40
TRACK_MAX_AGE_FRAMES = 60
CASE_RECREATE_COOLDOWN_FRAMES = _env_int("CASE_RECREATE_COOLDOWN_FRAMES", 180)
DEFERRED_SEND_AFTER_MISSING_FRAMES = _env_int(
    "DEFERRED_SEND_AFTER_MISSING_FRAMES", 6
)
PLATE_OCR_EVERY_N_FRAMES = 5       # refine interval (plate found, score low)
PLATE_OCR_TARGET_SCORE = 1.28
PLATE_OCR_MAX_ATTEMPTS_PER_TRACK = 8
PLATE_MIN_BBOX_AREA = 14000        # refine: bbox must be this large
PLATE_MIN_BOTTOM_Y_RATIO = 0.50   # refine: vehicle must be in lower half

# Eager mode — runs as soon as a vehicle is large enough; no direction req.
# Triggered while best_plate_text is None.
# The CARLA plate texture is genuinely sharp only during the last few frames
# before the vehicle leaves the FOV — so we must keep scanning right up to
# that moment.  Min area filters out far-away vehicles where OCR would just
# burn cycles on an illegible blur; budget=500 is effectively "until the
# vehicle is gone" (17 s @ 30 fps, longer than any realistic pass-through).
PLATE_OCR_EAGER_INTERVAL     = 1      # every frame
PLATE_OCR_EAGER_MIN_AREA     = 15000  # ~122×122 px — plate starts to be legible
PLATE_OCR_EAGER_MAX_ATTEMPTS = 500    # effectively unlimited for the track's life
ONCOMING_POST_EXIT_OCR_SECONDS = _env_float("ONCOMING_POST_EXIT_OCR_SECONDS", 1.0)
ONCOMING_POST_EXIT_OCR_MAX_CROPS = _env_int("ONCOMING_POST_EXIT_OCR_MAX_CROPS", 24)
ONCOMING_POST_EXIT_OCR_MIN_AREA = _env_int("ONCOMING_POST_EXIT_OCR_MIN_AREA", 9000)
YOLO_MODEL_PRIMARY = "yolov8s.pt"
#YOLO_MODEL_FALLBACK = "yolov8m.pt"
YOLO_IMGSZ_NORMAL = 960
YOLO_IMGSZ_ANALYSIS = 1152
YOLO_CONF_NORMAL = 0.25
YOLO_CONF_ANALYSIS = 0.18
YOLO_HALF_PRECISION = True
YOLO_MAX_DET = 120
GPU_UTIL_LIMIT_PCT = 95.0
GPU_VRAM_LIMIT_RATIO = 0.92

INFERENCE_DEVICE = _env_str("INFERENCE_DEVICE", "cuda")  # "auto", "cpu", "cuda"
OCR_GPU_MODE = _env_str("OCR_GPU_MODE", "on")  # "auto", "off", "on"
ENABLE_PREVIEW_WINDOW = _env_bool("ENABLE_PREVIEW_WINDOW", True)
SAVE_CASE_SKIP_LIVE_OCR_IF_HINT = _env_bool("SAVE_CASE_SKIP_LIVE_OCR_IF_HINT", True)
SAVE_CASE_MIN_HINT_SCORE = _env_float("SAVE_CASE_MIN_HINT_SCORE", 0.75)

STREAM_FPS = _env_int("STREAM_FPS", 30)
EVIDENCE_PRE_SECONDS = _env_int("EVIDENCE_PRE_SECONDS", 3)
EVIDENCE_POST_SECONDS = _env_int("EVIDENCE_POST_SECONDS", 4)
EVIDENCE_RING_SECONDS = _env_int("EVIDENCE_RING_SECONDS", 8)
EVIDENCE_VIDEO_FILE = _env_str("EVIDENCE_VIDEO_FILE", "evidence_clip.mp4")
EVIDENCE_VIDEO_CODEC = _env_str("EVIDENCE_VIDEO_CODEC", "mp4v")
# ONNX TL classifier gating.
# The bus spawns and accelerates for the first few seconds — skip ONNX during
# that window.  After the warmup, ONNX activates immediately when the scene
# is detected as stationary (no extra stable-frame wait).
STARTUP_WARMUP_FRAMES = int(STREAM_FPS * 2)   # first 2 s: always skip ONNX

# Keep analysis active for 1.5 s after the scene transitions from still to
# moving.  When the bus is stopped but a violator drives through from off-
# screen, pixels change and scene_is_stopped flips to False — this hold lets
# us keep catching the violation instead of losing the stop-line / TL context
# the instant any motion appears.
ANALYSIS_HOLD_SECONDS = _env_float("ANALYSIS_HOLD_SECONDS", 1.5)

VIOLATIONS_DIR = _env_str("VIOLATIONS_DIR", "violations")
CASES_DIR = os.path.join(VIOLATIONS_DIR, "cases")
REMOTE_DASHBOARD_URL = _env_str("REMOTE_DASHBOARD_URL", "http://127.0.0.1:8081")
REMOTE_DASHBOARD_TIMEOUT_SEC = _env_float("REMOTE_DASHBOARD_TIMEOUT_SEC", 2.5)
REMOTE_DASHBOARD_ENABLED = _env_bool("REMOTE_DASHBOARD_ENABLED", True)
REMOTE_MEDIA_UPLOAD_ENABLED = _env_bool("REMOTE_MEDIA_UPLOAD_ENABLED", True)
REMOTE_MEDIA_UPLOAD_TIMEOUT_SEC = _env_float("REMOTE_MEDIA_UPLOAD_TIMEOUT_SEC", 240.0)
REMOTE_INGEST_SHARED_TOKEN = _env_str("REMOTE_INGEST_SHARED_TOKEN", "")
EVIDENCE_HMAC_KEY = _env_str("EVIDENCE_HMAC_KEY", "")
EVIDENCE_HMAC_KEY_ID = _env_str("EVIDENCE_HMAC_KEY_ID", "evidence_hmac_key")
CAMERA_ID = _env_str("CAMERA_ID", "camera-001")
CAMERA_KEY_PART = _env_str("CAMERA_KEY_PART", "")
CAMERA_KEY_PART_ID = _env_str("CAMERA_KEY_PART_ID", "camera_key_part")
CAMERA_VERIFICATION_METHOD = "sha256(camera_identity_hash + dashboard_key_part)"
GEO_ENABLED = _env_bool("GEO_ENABLED", True)
GEO_PROVIDER = _env_str("GEO_PROVIDER", "frame-derived")
GEO_TOWN = _env_str("GEO_TOWN", "Town10HD")
GEO_LAT_NORTH = _env_float("GEO_LAT_NORTH", 40.755317)
GEO_LAT_SOUTH = _env_float("GEO_LAT_SOUTH", 40.742317)
GEO_LON_WEST = _env_float("GEO_LON_WEST", -73.994928)
GEO_LON_EAST = _env_float("GEO_LON_EAST", -73.975928)
_GEO_ZONE_NAMES_RAW = _env_str("GEO_ZONE_NAMES", "")
GEO_ZONE_NAMES = [
    zone.strip()
    for zone in _GEO_ZONE_NAMES_RAW.split(",")
    if zone.strip()
] or [
    "Downtown Ring",
    "Warehouse Curve",
    "Palm Avenue",
    "Tram Crossing",
    "Central Blocks",
]
GEO_USE_CARLA_WORLD_IF_AVAILABLE = _env_bool("GEO_USE_CARLA_WORLD_IF_AVAILABLE", True)
CARLA_REF_WORLD_X = _env_float("CARLA_REF_WORLD_X", 0.0)
CARLA_REF_WORLD_Y = _env_float("CARLA_REF_WORLD_Y", 0.0)
CARLA_REF_LAT = _env_float("CARLA_REF_LAT", 40.748817)
CARLA_REF_LON = _env_float("CARLA_REF_LON", -73.985428)
CARLA_X_TO_EAST_SIGN = _env_float("CARLA_X_TO_EAST_SIGN", 1.0)
CARLA_Y_TO_NORTH_SIGN = _env_float("CARLA_Y_TO_NORTH_SIGN", -1.0)
# ==========================================


os.makedirs(CASES_DIR, exist_ok=True)


ATTESTATION_EXCLUDED_FIELDS = {
    "camera_attestation_hmac",
    "manifest_sha256",
}
_GPU_UTIL_QUERY_AVAILABLE: Optional[bool] = None
_TORCH_MODULE: Any = None
_YOLO_CLASS: Any = None


def get_torch_module() -> Any:
    global _TORCH_MODULE
    if _TORCH_MODULE is None:
        print("[STARTUP] Importing PyTorch...", flush=True)
        import torch

        _TORCH_MODULE = torch
    return _TORCH_MODULE


def get_yolo_class() -> Any:
    global _YOLO_CLASS
    if _YOLO_CLASS is None:
        print("[STARTUP] Importing Ultralytics YOLO...", flush=True)
        from ultralytics import YOLO

        _YOLO_CLASS = YOLO
    return _YOLO_CLASS


def validate_runtime_config() -> None:
    missing = []
    if not EVIDENCE_HMAC_KEY:
        missing.append("EVIDENCE_HMAC_KEY")
    if not CAMERA_KEY_PART:
        missing.append("CAMERA_KEY_PART")
    if REMOTE_DASHBOARD_ENABLED and not REMOTE_INGEST_SHARED_TOKEN:
        missing.append("REMOTE_INGEST_SHARED_TOKEN")
    if missing:
        raise RuntimeError(
            "Missing required config values (set in .env.detector or environment): "
            + ", ".join(missing)
        )


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def generate_geo_payload(
    case_id: str,
    track_id: int,
    crossing_point: Tuple[int, int],
    frame_size: Tuple[int, int],
    stream_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not GEO_ENABLED:
        return None

    frame_w, frame_h = frame_size
    seed = hashlib.sha256(f"{CAMERA_ID}|{case_id}|{track_id}".encode("utf-8")).digest()

    if frame_w > 0:
        map_x_pct = int(
            np.clip(round((float(crossing_point[0]) / float(frame_w)) * 100.0), 0, 100)
        )
    else:
        map_x_pct = int(seed[2] * 100 / 255)
    if frame_h > 0:
        map_y_pct = int(
            np.clip(round((float(crossing_point[1]) / float(frame_h)) * 100.0), 0, 100)
        )
    else:
        map_y_pct = int(seed[3] * 100 / 255)

    # Deterministic world->WGS84 conversion if Carla world coordinates are available.
    # Expected optional keys in stream metadata:
    # - carla_world_x / world_x
    # - carla_world_y / world_y
    geo_lat: Optional[float] = None
    geo_lon: Optional[float] = None
    meta = stream_meta if isinstance(stream_meta, dict) else {}
    world_x = _safe_float(meta.get("carla_world_x", meta.get("world_x")))
    world_y = _safe_float(meta.get("carla_world_y", meta.get("world_y")))
    provider = GEO_PROVIDER
    if (
        GEO_USE_CARLA_WORLD_IF_AVAILABLE
        and world_x is not None
        and world_y is not None
    ):
        east_m = (world_x - CARLA_REF_WORLD_X) * CARLA_X_TO_EAST_SIGN
        north_m = (world_y - CARLA_REF_WORLD_Y) * CARLA_Y_TO_NORTH_SIGN
        meters_per_deg_lat = 111_320.0
        meters_per_deg_lon = max(
            1e-6, meters_per_deg_lat * math.cos(math.radians(CARLA_REF_LAT))
        )
        geo_lat = CARLA_REF_LAT + (north_m / meters_per_deg_lat)
        geo_lon = CARLA_REF_LON + (east_m / meters_per_deg_lon)
        provider = f"{GEO_PROVIDER}-carla-world"
    else:
        lat_north = max(GEO_LAT_NORTH, GEO_LAT_SOUTH)
        lat_south = min(GEO_LAT_NORTH, GEO_LAT_SOUTH)
        lon_west = min(GEO_LON_WEST, GEO_LON_EAST)
        lon_east = max(GEO_LON_WEST, GEO_LON_EAST)
        lat_span = lat_north - lat_south
        lon_span = lon_east - lon_west
        geo_lat = lat_north - (map_y_pct / 100.0) * lat_span
        geo_lon = lon_west + (map_x_pct / 100.0) * lon_span

    zone_name = GEO_ZONE_NAMES[seed[4] % len(GEO_ZONE_NAMES)]
    road_id = f"T10-R{int(seed[5]):03d}"
    return {
        "provider": provider,
        "town": GEO_TOWN,
        "lat": round(float(geo_lat), 6),
        "lon": round(float(geo_lon), 6),
        "map_x_pct": map_x_pct,
        "map_y_pct": map_y_pct,
        "map_label": f"{zone_name} / {road_id}",
    }


def canonical_manifest_bytes(manifest: Dict[str, Any]) -> bytes:
    def normalize_for_js_json(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: normalize_for_js_json(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [normalize_for_js_json(item) for item in value]
        if isinstance(value, tuple):
            return [normalize_for_js_json(item) for item in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            value = float(value)
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        return value

    payload = {
        key: value
        for key, value in manifest.items()
        if key not in ATTESTATION_EXCLUDED_FIELDS
    }
    payload = normalize_for_js_json(payload)
    return json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def apply_camera_attestation(manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest["camera_id"] = CAMERA_ID
    manifest["camera_verification_method"] = CAMERA_VERIFICATION_METHOD

    camera_key_part = CAMERA_KEY_PART
    if camera_key_part:
        identity_source = f"{CAMERA_ID}:{camera_key_part}".encode("utf-8")
        manifest["camera_identity_hash"] = hashlib.sha256(identity_source).hexdigest()
        attestation = hmac.new(
            camera_key_part.encode("utf-8"),
            canonical_manifest_bytes(manifest),
            hashlib.sha256,
        ).hexdigest()
        manifest["camera_attestation_hmac"] = attestation
        manifest["camera_attestation_key_env"] = CAMERA_KEY_PART_ID
    else:
        manifest["camera_identity_hash"] = None
        manifest["camera_attestation_hmac"] = None
        manifest["camera_attestation_key_env"] = None

    manifest["camera_attestation_alg"] = "hmac-sha256"
    manifest["manifest_sha256"] = hashlib.sha256(
        canonical_manifest_bytes(manifest)
    ).hexdigest()
    return manifest


class ViolationCaseStore:
    def __init__(
        self,
        api_base_url: str,
        timeout_sec: float = 2.5,
        enabled: bool = True,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.enabled = bool(enabled and self.api_base_url)
        self.media_upload_enabled = REMOTE_MEDIA_UPLOAD_ENABLED
        self._uploaded_media_keys_by_case: Dict[str, set] = {}

    def _post_json(
        self,
        endpoint: str,
        payload: Dict[str, Any],
        timeout_sec: Optional[float] = None,
    ) -> Tuple[bool, str]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if REMOTE_INGEST_SHARED_TOKEN:
            headers["X-Ingest-Token"] = REMOTE_INGEST_SHARED_TOKEN
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        timeout = self.timeout_sec if timeout_sec is None else max(0.5, float(timeout_sec))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if status >= 300:
                    return False, f"status={status}"
            return True, ""
        except Exception as exc:
            details = ""
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    details = exc.read(400).decode("utf-8", errors="ignore").strip()
                except Exception:
                    details = ""
            return False, details if details else str(exc)

    def _remember_uploaded_media(self, case_id: str, file_name: str, file_sha256: str) -> None:
        keys = self._uploaded_media_keys_by_case.setdefault(case_id, set())
        keys.add(f"{file_name}:{file_sha256}")

    def _is_media_uploaded(self, case_id: str, file_name: str, file_sha256: str) -> bool:
        keys = self._uploaded_media_keys_by_case.get(case_id, set())
        return f"{file_name}:{file_sha256}" in keys

    def _upload_case_media(self, manifest: Dict[str, Any], case_dir: str) -> None:
        if not self.media_upload_enabled:
            return

        case_id = manifest.get("case_id")
        if not case_id:
            return

        descriptors = [
            ("evidence_file", "evidence_sha256", "image/jpeg"),
            ("plate_file", None, "image/jpeg"),
            ("evidence_video_file", "evidence_video_sha256", "video/mp4"),
        ]

        files_payload = []
        for file_field, hash_field, mime_type in descriptors:
            file_name = manifest.get(file_field)
            if not file_name:
                continue

            candidate_path = file_name
            if not os.path.isabs(candidate_path):
                candidate_path = os.path.join(case_dir, file_name)
            if not os.path.exists(candidate_path):
                continue

            try:
                with open(candidate_path, "rb") as file_obj:
                    file_bytes = file_obj.read()
            except Exception as exc:
                print(f"[REMOTE] Failed to read media {candidate_path}: {exc}")
                continue

            if not file_bytes:
                continue

            file_sha256 = hashlib.sha256(file_bytes).hexdigest()
            declared_hash = manifest.get(hash_field) if hash_field else None
            if declared_hash and declared_hash != file_sha256:
                print(
                    f"[REMOTE] Skip media {file_name}: hash mismatch "
                    f"(manifest={declared_hash}, actual={file_sha256})"
                )
                continue

            if self._is_media_uploaded(case_id, file_name, file_sha256):
                continue

            files_payload.append(
                {
                    "name": file_name,
                    "sha256": file_sha256,
                    "mime_type": mime_type,
                    "content_b64": base64.b64encode(file_bytes).decode("ascii"),
                }
            )

        if not files_payload:
            return

        endpoint = f"{self.api_base_url}/api/cases/{case_id}/media"
        ok, details = self._post_json(
            endpoint,
            {"files": files_payload},
            timeout_sec=REMOTE_MEDIA_UPLOAD_TIMEOUT_SEC,
        )
        if not ok:
            print(f"[REMOTE] Media upload failed for {case_id}: {details}")
            return

        for file_payload in files_payload:
            self._remember_uploaded_media(
                case_id=case_id,
                file_name=file_payload["name"],
                file_sha256=file_payload["sha256"],
            )
        print(f"[REMOTE] Media uploaded for {case_id}: {len(files_payload)} file(s)")

    def upsert_case_from_manifest(self, manifest_path: str, case_dir: str) -> None:
        if not self.enabled:
            return
        if not os.path.exists(manifest_path):
            return

        try:
            with open(manifest_path, "r", encoding="utf-8") as file_obj:
                manifest = json.load(file_obj)
        except Exception as exc:
            print(f"[REMOTE] Failed to load manifest {manifest_path}: {exc}")
            return

        if not isinstance(manifest, dict):
            print(f"[REMOTE] Manifest is not an object: {manifest_path}")
            return

        case_id = manifest.get("case_id")
        if not case_id:
            print(f"[REMOTE] Missing case_id in manifest: {manifest_path}")
            return

        endpoint = f"{self.api_base_url}/api/cases/upsert"
        safe_case_dir = os.path.basename(os.path.normpath(case_dir))
        if not safe_case_dir:
            safe_case_dir = f"cases/{case_id}"
        ok, details = self._post_json(
            endpoint,
            {
                "manifest": manifest,
                "case_dir": safe_case_dir,
            },
        )
        if not ok:
            print(f"[REMOTE] Upsert failed for {case_id}: {details}")
            return

        self._upload_case_media(manifest, case_dir)


def resolve_inference_device() -> str:
    torch = get_torch_module()
    mode = INFERENCE_DEVICE.lower().strip()
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def should_use_ocr_gpu(inference_device: str) -> bool:
    mode = OCR_GPU_MODE.lower().strip()
    if mode == "off":
        return False
    if mode == "on":
        return inference_device.startswith("cuda")
    return inference_device.startswith("cuda")


def get_gpu_metrics(inference_device: str) -> Tuple[Optional[float], Optional[float]]:
    global _GPU_UTIL_QUERY_AVAILABLE
    torch = get_torch_module()
    if not inference_device.startswith("cuda"):
        return None, None
    if not torch.cuda.is_available():
        return None, None

    utilization_pct: Optional[float] = None
    if _GPU_UTIL_QUERY_AVAILABLE is not False:
        try:
            utilization_pct = float(torch.cuda.utilization(device=inference_device))
            _GPU_UTIL_QUERY_AVAILABLE = True
        except Exception:
            _GPU_UTIL_QUERY_AVAILABLE = False

    vram_ratio: Optional[float] = None
    try:
        free_b, total_b = torch.cuda.mem_get_info(device=torch.device(inference_device))
        if total_b > 0:
            used_b = max(0, total_b - free_b)
            vram_ratio = float(used_b / float(total_b))
    except Exception:
        vram_ratio = None
    return utilization_pct, vram_ratio


def is_gpu_guard_active(inference_device: str) -> Tuple[bool, Optional[float], Optional[float]]:
    gpu_util_pct, gpu_vram_ratio = get_gpu_metrics(inference_device)
    util_over = gpu_util_pct is not None and gpu_util_pct >= GPU_UTIL_LIMIT_PCT
    vram_over = gpu_vram_ratio is not None and gpu_vram_ratio >= GPU_VRAM_LIMIT_RATIO
    return bool(util_over or vram_over), gpu_util_pct, gpu_vram_ratio


class _SvBox:
    """Thin adapter so supervision-tracked detections look like YOLO box objects.

    The vehicle loop accesses box.cls[0], box.conf[0], box.id, box.id[0],
    and box.xyxy[0].  This wrapper satisfies all four without touching the
    loop body.
    """
    __slots__ = ("cls", "conf", "id", "xyxy")

    def __init__(self, cls_id: int, conf: float,
                 track_id: Optional[int], xyxy) -> None:
        self.cls  = (cls_id,)
        self.conf = (conf,)
        self.id   = (track_id,) if track_id is not None else None
        self.xyxy = (xyxy,)


@dataclass
class DeferredViolationCapture:
    case_id: str
    case_dir: str
    manifest_path: str
    created_at_utc: str
    violation_type: str
    violation_label: str
    evidence_frame: np.ndarray
    bbox: Tuple[int, int, int, int]
    evidence_point: Tuple[int, int]
    direction: str
    motion_angle_deg: Optional[float]
    monitored_motion_lane: Optional[str]
    oncoming_motion_lane: Optional[str]
    center_line: Optional[CenterLineEstimate]
    center_line_offset_px: Optional[float]
    violation_point_type: str
    stream_meta: Optional[Dict[str, Any]]
    started_frame_idx: int


@dataclass
class TrackState:
    history: Deque[Tuple[int, int]] = field(
        default_factory=lambda: deque(maxlen=TRACK_HISTORY_LEN)
    )
    last_line_side: Optional[float] = None
    last_seen_frame: int = 0
    case_id: Optional[str] = None
    case_violation_type: Optional[str] = None
    oncoming_confirm_frames: int = 0
    oncoming_pending_since_frame: Optional[int] = None
    deferred_violation: Optional[DeferredViolationCapture] = None
    last_vehicle_crop: Optional[np.ndarray] = None
    best_plate_text: Optional[str] = None
    best_plate_conf: Optional[float] = None
    best_plate_score: float = -1.0
    best_plate_roi: Optional[np.ndarray] = None
    last_plate_ocr_frame: int = -9999
    plate_ocr_attempts: int = 0       # total attempts (eager + refine combined)
    plate_eager_attempts: int = 0     # eager-only counter; refine uses plate_ocr_attempts
    plate_vote_scores: Dict[str, float] = field(default_factory=dict)
    plate_vote_counts: Dict[str, int] = field(default_factory=dict)
    plate_best_score_by_text: Dict[str, float] = field(default_factory=dict)
    plate_roi_by_text: Dict[str, np.ndarray] = field(default_factory=dict)
    plate_conf_by_text: Dict[str, float] = field(default_factory=dict)
    plate_crop_history: Deque[Tuple[int, int, int, np.ndarray]] = field(
        default_factory=lambda: deque(
            maxlen=max(1, int(STREAM_FPS * max(1.5, ONCOMING_POST_EXIT_OCR_SECONDS + 0.5)))
        )
    )


@dataclass
class PendingViolationEvent:
    case_id: str
    case_dir: str
    manifest_path: str
    started_at: float
    pre_frame_bytes: List[bytes]
    post_frame_bytes: List[bytes] = field(default_factory=list)
    target_post_frames: Optional[int] = 0


class EvidenceRecorder:
    def __init__(
        self,
        fps: int,
        pre_seconds: int,
        post_seconds: int,
        ring_seconds: int,
    ) -> None:
        self.fps = max(1, int(fps))
        self.pre_frames = max(1, int(self.fps * pre_seconds))
        self.post_frames = max(1, int(self.fps * post_seconds))
        self.ring_buffer: Deque[bytes] = deque(maxlen=max(1, int(self.fps * ring_seconds)))
        self.pending_events: Dict[str, PendingViolationEvent] = {}

    def add_frame(self, frame_bytes: bytes) -> None:
        self.ring_buffer.append(frame_bytes)
        for event in self.pending_events.values():
            if (
                event.target_post_frames is None
                or len(event.post_frame_bytes) < event.target_post_frames
            ):
                event.post_frame_bytes.append(frame_bytes)

    def start_event(
        self,
        case_id: str,
        case_dir: str,
        manifest_path: str,
        target_post_frames: Optional[int] = None,
    ) -> None:
        pre = list(self.ring_buffer)[-self.pre_frames :]
        self.pending_events[case_id] = PendingViolationEvent(
            case_id=case_id,
            case_dir=case_dir,
            manifest_path=manifest_path,
            started_at=time.time(),
            pre_frame_bytes=pre,
            target_post_frames=self.post_frames
            if target_post_frames is None
            else target_post_frames,
        )

    def finalize_ready_events(self) -> List[Tuple[str, str]]:
        finalized: List[Tuple[str, str]] = []
        ready_case_ids = [
            case_id
            for case_id, event in self.pending_events.items()
            if event.target_post_frames is not None
            and len(event.post_frame_bytes) >= event.target_post_frames
        ]

        for case_id in ready_case_ids:
            event = self.pending_events.pop(case_id)
            video_path, sha256, frame_count = self._write_event_video(event)
            if video_path:
                self._update_manifest(event, video_path, sha256, frame_count)
                finalized.append((case_id, video_path))
        return finalized

    def finalize_event(self, case_id: str) -> Optional[Tuple[str, str]]:
        event = self.pending_events.pop(case_id, None)
        if event is None:
            return None
        video_path, sha256, frame_count = self._write_event_video(event)
        if not video_path:
            return None
        self._update_manifest(event, video_path, sha256, frame_count)
        return case_id, video_path

    def finalize_all_events(self) -> List[Tuple[str, str]]:
        finalized: List[Tuple[str, str]] = []
        for case_id in list(self.pending_events.keys()):
            event = self.pending_events.pop(case_id)
            video_path, sha256, frame_count = self._write_event_video(event)
            if video_path:
                self._update_manifest(event, video_path, sha256, frame_count)
                finalized.append((case_id, video_path))
        return finalized

    def pending_count(self) -> int:
        return len(self.pending_events)

    def _decode_frame(self, frame_bytes: bytes) -> Optional[np.ndarray]:
        np_array = np.frombuffer(frame_bytes, dtype=np.uint8)
        return cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    def _write_event_video(
        self, event: PendingViolationEvent
    ) -> Tuple[Optional[str], Optional[str], int]:
        all_frame_bytes = event.pre_frame_bytes + event.post_frame_bytes
        if not all_frame_bytes:
            return None, None, 0

        first_frame = None
        for frame_bytes in all_frame_bytes:
            first_frame = self._decode_frame(frame_bytes)
            if first_frame is not None:
                break
        if first_frame is None:
            return None, None, 0

        frame_h, frame_w = first_frame.shape[:2]
        video_path = os.path.join(event.case_dir, EVIDENCE_VIDEO_FILE)
        writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*EVIDENCE_VIDEO_CODEC),
            float(self.fps),
            (frame_w, frame_h),
        )

        frame_count = 0
        for frame_bytes in all_frame_bytes:
            frame = self._decode_frame(frame_bytes)
            if frame is None:
                continue
            if frame.shape[1] != frame_w or frame.shape[0] != frame_h:
                frame = cv2.resize(frame, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
            frame_count += 1

        writer.release()

        if frame_count == 0 or not os.path.exists(video_path):
            return None, None, 0

        if not self._is_video_file_valid(video_path):
            print(f"[VIDEO] Invalid/corrupted video file skipped: {video_path}")
            return None, None, 0

        with open(video_path, "rb") as file_obj:
            video_sha256 = hashlib.sha256(file_obj.read()).hexdigest()
        return video_path, video_sha256, frame_count

    def _is_video_file_valid(self, video_path: str) -> bool:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return False

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        ret, _ = cap.read()
        cap.release()

        if not ret:
            return False
        if fps <= 0.0:
            return False
        if total_frames <= 0.0:
            return False
        return True

    def _update_manifest(
        self,
        event: PendingViolationEvent,
        video_path: str,
        video_sha256: Optional[str],
        frame_count: int,
    ) -> None:
        manifest = {}
        if os.path.exists(event.manifest_path):
            try:
                with open(event.manifest_path, "r", encoding="utf-8") as file_obj:
                    manifest = json.load(file_obj)
            except Exception:
                manifest = {}

        manifest["evidence_video_file"] = os.path.basename(video_path)
        manifest["evidence_video_sha256"] = video_sha256
        manifest["evidence_video_fps"] = self.fps
        manifest["evidence_video_frame_count"] = frame_count
        manifest["evidence_pre_seconds"] = EVIDENCE_PRE_SECONDS
        manifest["evidence_post_seconds"] = EVIDENCE_POST_SECONDS
        apply_camera_attestation(manifest)

        with open(event.manifest_path, "w", encoding="utf-8") as file_obj:
            json.dump(manifest, file_obj, ensure_ascii=False, indent=2)


def angle_in_interval(angle_deg: float, start_deg: float, end_deg: float) -> bool:
    if start_deg <= end_deg:
        return start_deg <= angle_deg <= end_deg
    return angle_deg >= start_deg or angle_deg <= end_deg


def classify_motion_sector(angle_deg: Optional[float]) -> str:
    if angle_deg is None:
        return "UNKNOWN"

    if angle_in_interval(angle_deg, 0.0, 30.0) or angle_in_interval(angle_deg, 330.0, 360.0):
        return "RIGHT"
    if angle_in_interval(angle_deg, 30.0, 65.0):
        return "DOWN_RIGHT"
    if angle_in_interval(angle_deg, 65.0, 115.0):
        return "DOWN"
    if angle_in_interval(angle_deg, 115.0, 150.0):
        return "DOWN_LEFT"
    if angle_in_interval(angle_deg, 150.0, 210.0):
        return "LEFT"
    if angle_in_interval(angle_deg, 210.0, 250.0):
        return "UP_LEFT"
    if angle_in_interval(angle_deg, 250.0, 290.0):
        return "UP"
    return "UP_RIGHT"


def get_vehicle_motion(
    history: Deque[Tuple[int, int]]
) -> Tuple[str, Optional[float], float]:
    if len(history) < MOTION_MIN_HISTORY_POINTS:
        return "UNKNOWN", None, 0.0

    window = min(MOTION_WINDOW_POINTS, len(history) - 1)
    start_x, start_y = history[-(window + 1)]
    end_x, end_y = history[-1]

    dx = float(end_x - start_x)
    dy = float(end_y - start_y)
    displacement = float(np.hypot(dx, dy))
    if displacement < MOTION_MIN_DISPLACEMENT_PX:
        return "UNKNOWN", None, displacement

    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    if angle_deg < 0.0:
        angle_deg += 360.0

    sector = classify_motion_sector(angle_deg)
    return sector, angle_deg, displacement


def get_quick_monitored_motion(
    history: Deque[Tuple[int, int]]
) -> Tuple[Optional[str], Optional[float]]:
    if len(history) < 2:
        return None, None

    start_x, start_y = history[-2]
    end_x, end_y = history[-1]
    dx = float(end_x - start_x)
    dy = float(end_y - start_y)
    displacement = float(np.hypot(dx, dy))
    if displacement < QUICK_MOTION_MIN_DISPLACEMENT_PX:
        return None, None

    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    if angle_deg < 0.0:
        angle_deg += 360.0
    return get_monitored_motion_lane(angle_deg), angle_deg


def clip_bbox(
    x1: int, y1: int, x2: int, y2: int, frame_shape: Tuple[int, int, int]
) -> Tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    return (
        max(0, min(x1, width - 1)),
        max(0, min(y1, height - 1)),
        max(0, min(x2, width)),
        max(0, min(y2, height)),
    )


def update_track_plate_memory(
    state: TrackState,
    plate_text: Optional[str],
    plate_conf: Optional[float],
    plate_roi: Optional[np.ndarray],
    plate_score: float,
) -> None:
    if not plate_text or plate_score <= 0.0:
        return

    state.plate_vote_scores[plate_text] = state.plate_vote_scores.get(plate_text, 0.0) + plate_score
    state.plate_vote_counts[plate_text] = state.plate_vote_counts.get(plate_text, 0) + 1

    previous_best = state.plate_best_score_by_text.get(plate_text, -1.0)
    if plate_score > previous_best:
        state.plate_best_score_by_text[plate_text] = plate_score
        state.plate_conf_by_text[plate_text] = float(plate_conf) if plate_conf is not None else 0.0
        if plate_roi is not None and plate_roi.size > 0:
            state.plate_roi_by_text[plate_text] = plate_roi.copy()

    best_text, best_conf, best_roi, best_score = get_best_track_plate(state)
    if best_text is not None:
        state.best_plate_text = best_text
        state.best_plate_conf = best_conf
        state.best_plate_roi = best_roi.copy() if best_roi is not None else None
        state.best_plate_score = best_score


def get_best_track_plate(
    state: TrackState,
    allow_single_min_score: Optional[float] = None,
) -> Tuple[Optional[str], Optional[float], Optional[np.ndarray], float]:
    if not state.plate_vote_scores:
        return None, None, None, -1.0

    candidate_texts = [
        text for text, count in state.plate_vote_counts.items() if count >= 2
    ]
    if not candidate_texts:
        candidate_texts = [
            text
            for text, score in state.plate_best_score_by_text.items()
            if score >= 1.15
        ]
    if not candidate_texts and allow_single_min_score is not None:
        candidate_texts = [
            text
            for text, score in state.plate_best_score_by_text.items()
            if score >= allow_single_min_score
        ]
    if not candidate_texts:
        return None, None, None, -1.0

    best_text = None
    best_total = -1.0
    for text in candidate_texts:
        vote = state.plate_vote_scores.get(text, 0.0)
        count = state.plate_vote_counts.get(text, 0)
        count_bonus = 0.45 * max(0, count - 1)
        best_obs_score = state.plate_best_score_by_text.get(text, 0.0)
        total = vote + count_bonus + 0.25 * best_obs_score
        if total > best_total:
            best_total = total
            best_text = text

    if best_text is None:
        return None, None, None, -1.0

    best_conf = state.plate_conf_by_text.get(best_text, None)
    best_roi = state.plate_roi_by_text.get(best_text, None)
    return best_text, best_conf, best_roi, best_total


def remember_plate_crop_candidate(
    state: TrackState,
    frame_idx: int,
    vehicle_crop: np.ndarray,
    bbox_area: int,
    bottom_y: int,
) -> None:
    if vehicle_crop is None or vehicle_crop.size == 0:
        return
    if bbox_area < ONCOMING_POST_EXIT_OCR_MIN_AREA:
        return
    state.plate_crop_history.append(
        (int(frame_idx), int(bbox_area), int(bottom_y), vehicle_crop.copy())
    )


def run_post_exit_plate_ocr(
    state: TrackState,
    plate_recognizer: PlateRecognizer,
    current_frame_idx: int,
    track_id: int,
) -> Tuple[Optional[str], Optional[float], Optional[np.ndarray], float]:
    if state.best_plate_text is not None and state.best_plate_score >= PLATE_OCR_TARGET_SCORE:
        return get_best_track_plate(state)

    if not state.plate_crop_history:
        return get_best_track_plate(
            state, allow_single_min_score=SAVE_CASE_MIN_HINT_SCORE
        )

    history_window_frames = max(1, int(round(STREAM_FPS * ONCOMING_POST_EXIT_OCR_SECONDS)))
    cutoff_frame = current_frame_idx - history_window_frames
    recent_crops = [
        item for item in state.plate_crop_history if item[0] >= cutoff_frame
    ]
    if not recent_crops:
        recent_crops = list(state.plate_crop_history)

    selected = recent_crops[-max(1, ONCOMING_POST_EXIT_OCR_MAX_CROPS) :]
    processed = 0
    for _, _, _, crop in reversed(selected):
        if crop is None or crop.size == 0:
            continue
        plate_text_now, plate_conf_now, plate_roi_now = plate_recognizer.recognize(crop)
        state.plate_ocr_attempts += 1
        processed += 1
        plate_score_now = score_plate_result(
            plate_text_now, plate_conf_now, plate_roi_now
        )
        update_track_plate_memory(
            state, plate_text_now, plate_conf_now, plate_roi_now, plate_score_now
        )
        best_text, _, _, best_score = get_best_track_plate(
            state, allow_single_min_score=SAVE_CASE_MIN_HINT_SCORE
        )
        if best_text is not None and best_score >= PLATE_OCR_TARGET_SCORE:
            break

    best_text, best_conf, best_roi, best_score = get_best_track_plate(
        state, allow_single_min_score=SAVE_CASE_MIN_HINT_SCORE
    )
    if processed > 0:
        print(
            f"[OCR-POST] track={track_id} crops={processed}/{len(selected)} "
            f"best={best_text or 'UNKNOWN'} score={best_score:.2f}"
        )
    return best_text, best_conf, best_roi, best_score


def allocate_case_paths(track_id: int) -> Tuple[str, str, str]:
    timestamp = datetime.now(timezone.utc)
    case_id = f"case_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}_id{track_id}"
    case_dir = os.path.join(CASES_DIR, case_id)
    os.makedirs(case_dir, exist_ok=True)
    manifest_path = os.path.join(case_dir, "manifest.json")
    return case_id, case_dir, manifest_path


def clone_center_line(
    center_line: Optional[CenterLineEstimate],
) -> Optional[CenterLineEstimate]:
    if center_line is None:
        return None
    return CenterLineEstimate(
        p1=tuple(center_line.p1),
        p2=tuple(center_line.p2),
        left_p1=tuple(center_line.left_p1),
        left_p2=tuple(center_line.left_p2),
        right_p1=tuple(center_line.right_p1),
        right_p2=tuple(center_line.right_p2),
        source=str(center_line.source),
        misses=int(center_line.misses),
    )


def save_violation_case(
    frame: np.ndarray,
    track_id: int,
    bbox: Tuple[int, int, int, int],
    direction: str,
    motion_angle_deg: Optional[float],
    monitored_motion_lane: Optional[str],
    plate_recognizer: PlateRecognizer,
    evidence_point: Tuple[int, int],
    violation_type: str,
    violation_label: str,
    stable_light_state: Optional[str] = None,
    raw_light_state: Optional[str] = None,
    stop_line: Optional[StopLineEstimate] = None,
    oncoming_motion_lane: Optional[str] = None,
    center_line: Optional[CenterLineEstimate] = None,
    center_line_offset_px: Optional[float] = None,
    violation_point_type: str = "bbox_bottom_center",
    plate_hint_text: Optional[str] = None,
    plate_hint_conf: Optional[float] = None,
    plate_hint_roi: Optional[np.ndarray] = None,
    ocr_vehicle_crop: Optional[np.ndarray] = None,
    stream_meta: Optional[Dict[str, Any]] = None,
    created_at_utc: Optional[str] = None,
    case_id: Optional[str] = None,
    case_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> Tuple[str, Optional[str], str, str]:
    timestamp = datetime.now(timezone.utc)
    if not case_id or not case_dir or not manifest_path:
        case_id, case_dir, manifest_path = allocate_case_paths(track_id)

    x1, y1, x2, y2 = bbox
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, frame.shape)

    evidence = frame.copy()
    if stop_line is not None:
        cv2.line(evidence, stop_line.p1, stop_line.p2, (0, 0, 255), 3)
    if center_line is not None:
        draw_center_line_guides(evidence, center_line)
    cv2.rectangle(evidence, (x1, y1), (x2, y2), (0, 0, 255), 4)
    cv2.circle(evidence, evidence_point, 6, (0, 0, 255), -1)
    cv2.putText(
        evidence,
        f"{violation_label} ID:{track_id}",
        (x1, max(20, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    evidence_path = os.path.join(case_dir, "evidence.jpg")
    cv2.imwrite(evidence_path, evidence)

    if ocr_vehicle_crop is not None and ocr_vehicle_crop.size > 0:
        vehicle_crop = ocr_vehicle_crop.copy()
    else:
        vehicle_crop = frame[y1:y2, x1:x2]
    plate_text = None
    plate_confidence = None
    plate_roi = None
    live_score = -1.0
    hint_score = score_plate_result(plate_hint_text, plate_hint_conf, plate_hint_roi)
    use_hint_only = (
        SAVE_CASE_SKIP_LIVE_OCR_IF_HINT and hint_score >= SAVE_CASE_MIN_HINT_SCORE
    )

    if use_hint_only:
        plate_text = plate_hint_text
        plate_confidence = plate_hint_conf
        plate_roi = plate_hint_roi.copy() if plate_hint_roi is not None else None
    else:
        plate_text, plate_confidence, plate_roi = plate_recognizer.recognize(vehicle_crop)
        live_score = score_plate_result(plate_text, plate_confidence, plate_roi)
        if hint_score > live_score:
            plate_text = plate_hint_text
            plate_confidence = plate_hint_conf
            plate_roi = plate_hint_roi.copy() if plate_hint_roi is not None else plate_roi

    plate_image_path = None
    if plate_roi is not None and plate_roi.size > 0:
        plate_image_path = os.path.join(case_dir, "plate_crop.jpg")
        cv2.imwrite(plate_image_path, plate_roi)

    with open(evidence_path, "rb") as file_obj:
        evidence_bytes = file_obj.read()
    evidence_sha256 = hashlib.sha256(evidence_bytes).hexdigest()

    base_manifest = {
        "case_id": case_id,
        "violation_type": violation_type,
        "status": "pending_review",
        "created_at_utc": created_at_utc or timestamp.isoformat(),
        "track_id": track_id,
        "stable_light_state": stable_light_state,
        "raw_light_state": raw_light_state,
        "direction": direction,
        "motion_angle_deg": motion_angle_deg,
        "monitored_motion_lane": monitored_motion_lane,
        "oncoming_motion_lane": oncoming_motion_lane,
        "violation_point_type": violation_point_type,
        "crossing_point": {"x": int(evidence_point[0]), "y": int(evidence_point[1])},
        "stop_line": (
            {
                "p1": {"x": int(stop_line.p1[0]), "y": int(stop_line.p1[1])},
                "p2": {"x": int(stop_line.p2[0]), "y": int(stop_line.p2[1])},
                "source": stop_line.source,
            }
            if stop_line is not None
            else None
        ),
        "center_line": (
            {
                "p1": {"x": int(center_line.p1[0]), "y": int(center_line.p1[1])},
                "p2": {"x": int(center_line.p2[0]), "y": int(center_line.p2[1])},
                "left_p1": {
                    "x": int(center_line.left_p1[0]),
                    "y": int(center_line.left_p1[1]),
                },
                "left_p2": {
                    "x": int(center_line.left_p2[0]),
                    "y": int(center_line.left_p2[1]),
                },
                "right_p1": {
                    "x": int(center_line.right_p1[0]),
                    "y": int(center_line.right_p1[1]),
                },
                "right_p2": {
                    "x": int(center_line.right_p2[0]),
                    "y": int(center_line.right_p2[1]),
                },
                "source": center_line.source,
            }
            if center_line is not None
            else None
        ),
        "center_line_offset_px": (
            round(float(center_line_offset_px), 2)
            if center_line_offset_px is not None
            else None
        ),
        "geo": generate_geo_payload(
            case_id=case_id,
            track_id=track_id,
            crossing_point=evidence_point,
            frame_size=(frame_w, frame_h),
            stream_meta=stream_meta,
        ),
        "bbox_xyxy": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
        "frame_size": {"width": int(frame_w), "height": int(frame_h)},
        "evidence_file": os.path.basename(evidence_path),
        "plate_file": os.path.basename(plate_image_path) if plate_image_path else None,
        "plate_text": plate_text,
        "plate_confidence": plate_confidence,
        "evidence_video_file": None,
        "evidence_video_sha256": None,
        "evidence_video_fps": STREAM_FPS,
        "evidence_video_frame_count": 0,
    }

    signature = None
    key = EVIDENCE_HMAC_KEY
    if key:
        payload = f"{case_id}:{evidence_sha256}".encode("utf-8")
        signature = hmac.new(
            key.encode("utf-8"),
            evidence_bytes + payload,
            hashlib.sha256,
        ).hexdigest()

    manifest = dict(base_manifest)
    manifest["evidence_sha256"] = evidence_sha256
    manifest["evidence_hmac_sha256"] = signature
    manifest["evidence_hmac_key_env"] = EVIDENCE_HMAC_KEY_ID if signature else None
    manifest["evidence_hmac_scheme"] = "evidence_bytes + case_id:evidence_sha256"
    apply_camera_attestation(manifest)

    with open(manifest_path, "w", encoding="utf-8") as file_obj:
        json.dump(manifest, file_obj, ensure_ascii=False, indent=2)

    return case_id, plate_text, case_dir, manifest_path


def check_preview_window_available() -> bool:
    if not ENABLE_PREVIEW_WINDOW:
        return False
    try:
        cv2.namedWindow("Violation Detector - PC2", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("Violation Detector - PC2")
        return True
    except cv2.error:
        return False


def recv_stream_message(
    socket: zmq.Socket,
) -> Tuple[Optional[bytes], Optional[Dict[str, Any]]]:
    parts = socket.recv_multipart()
    if not parts:
        return None, None

    frame_bytes = parts[0]
    meta: Optional[Dict[str, Any]] = None
    if len(parts) >= 2:
        try:
            decoded = json.loads(parts[1].decode("utf-8"))
            if isinstance(decoded, dict):
                meta = decoded
        except Exception:
            meta = None
    return frame_bytes, meta


def main() -> None:
    validate_runtime_config()
    inference_device = resolve_inference_device()
    use_ocr_gpu = should_use_ocr_gpu(inference_device)
    module_dir = os.path.dirname(os.path.abspath(__file__))
    model_candidates = [
        os.path.join(module_dir, YOLO_MODEL_PRIMARY),
        os.path.join(module_dir, "..", YOLO_MODEL_PRIMARY),
        YOLO_MODEL_PRIMARY,
        os.path.join(module_dir, YOLO_MODEL_PRIMARY),
        os.path.join(module_dir, "..", YOLO_MODEL_PRIMARY),
        YOLO_MODEL_PRIMARY,
    ]
    model_path = next((path for path in model_candidates if os.path.exists(path)), YOLO_MODEL_PRIMARY)

    print("[STARTUP] Loading YOLO model with ByteTrack...", flush=True)
    yolo_class = get_yolo_class()
    model = yolo_class(model_path)
    if inference_device.startswith("cuda"):
        model.to(inference_device)

    plate_recognizer = PlateRecognizer(
        use_gpu=use_ocr_gpu,
        debug=False,
        log_fn=None,
    )
    preview_available = check_preview_window_available()
    print(f"Inference device: {inference_device}")
    print(f"YOLO model: {os.path.basename(model_path)}")
    print(f"ALPR backend: {plate_recognizer.backend} | OCR GPU: {plate_recognizer.use_gpu}")
    print(f"[CAMERA] id={CAMERA_ID}")
    if not preview_available:
        print("[PREVIEW] OpenCV HighGUI unavailable. Running without cv2.imshow.")

    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVTIMEO, 5000)

    track_states: Dict[int, TrackState] = {}
    recent_case_frames: Dict[Tuple[int, str], int] = {}

    # External tracker — supervision ByteTrack keeps IDs stable even when
    # YOLO's imgsz switches between analysis/normal mode (the main cause of
    # ID churn with the built-in tracker).  Falls back to YOLO's tracker if
    # supervision is not installed.
    if _SV_AVAILABLE:
        sv_tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=60,       # matches TRACK_MAX_AGE_FRAMES
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )
        print("[TRACKER] supervision ByteTrack active")
    else:
        sv_tracker = None
        print("[TRACKER] supervision not installed — using YOLO ByteTrack fallback")

    case_store = ViolationCaseStore(
        api_base_url=REMOTE_DASHBOARD_URL,
        timeout_sec=REMOTE_DASHBOARD_TIMEOUT_SEC,
        enabled=REMOTE_DASHBOARD_ENABLED,
    )
    if case_store.enabled:
        print(f"[REMOTE] Case API: {REMOTE_DASHBOARD_URL}")
    else:
        print("[REMOTE] Disabled (REMOTE_DASHBOARD_ENABLED=0)")
    evidence_recorder = EvidenceRecorder(
        fps=STREAM_FPS,
        pre_seconds=EVIDENCE_PRE_SECONDS,
        post_seconds=EVIDENCE_POST_SECONDS,
        ring_seconds=EVIDENCE_RING_SECONDS,
    )
    light_state_window: Deque[str] = make_light_state_window()
    stable_light_state = "UNKNOWN"
    raw_light_state = "UNKNOWN"
    unknown_streak = 0
    frame_idx = 0
    stop_line: Optional[StopLineEstimate] = None
    center_line: Optional[CenterLineEstimate] = None
    scene_stability = SceneStabilityState()
    analysis_hold_frames = 0

    try:
        socket.connect(ZMQ_SUB_ADDRESS)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        print(f"Connected to edge stream: {ZMQ_SUB_ADDRESS}")

        while True:
            try:
                frame_bytes, stream_meta = recv_stream_message(socket)
            except zmq.error.Again:
                print("No frames for 5s. Waiting for stream...")
                continue

            if not frame_bytes:
                continue
            np_array = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            clean_frame = frame.copy()

            if stop_line is None:
                stop_line = initial_stop_line_for_frame(frame.shape)

            evidence_recorder.add_frame(frame_bytes)
            frame_idx += 1
            scene_is_stopped, scene_mean_diff, scene_changed_ratio = update_scene_stability(
                frame, scene_stability
            )
            hold_max_frames = max(1, int(round(STREAM_FPS * ANALYSIS_HOLD_SECONDS)))
            if scene_is_stopped:
                analysis_hold_frames = hold_max_frames
            elif analysis_hold_frames > 0:
                analysis_hold_frames -= 1

            analysis_active = scene_is_stopped or analysis_hold_frames > 0
            gpu_guard_active, gpu_util_pct, gpu_vram_ratio = is_gpu_guard_active(
                inference_device
            )
            analysis_imgsz = YOLO_IMGSZ_ANALYSIS
            analysis_conf = YOLO_CONF_ANALYSIS
            if gpu_guard_active:
                analysis_imgsz = YOLO_IMGSZ_NORMAL
                analysis_conf = max(YOLO_CONF_NORMAL, YOLO_CONF_ANALYSIS)

            tl_boxes = []
            center_line = maybe_update_center_line(clean_frame, frame_idx, center_line)
            approach_sign = 1.0
            if analysis_active:
                stop_line = maybe_update_stop_line(clean_frame, frame_idx, stop_line)
                approach_sign = (
                    1.0
                    if point_side_of_line(
                        stop_line.approach_point, stop_line.p1, stop_line.p2
                    )
                    >= 0
                    else -1.0
                )
            else:
                stable_light_state = "UNKNOWN"
                raw_light_state = "UNKNOWN"
                unknown_streak = 0
                light_state_window.clear()

            # When the ONNX TL classifier is loaded we never need YOLO to
            # detect traffic lights (class 9).  Dropping it reduces the
            # detection head workload and frees tracker slots for vehicles.
            yolo_classes = (
                VEHICLE_ONLY_CLASSES
                if (not analysis_active or is_tl_onnx_ready())
                else TARGET_CLASSES
            )
            _half = bool(YOLO_HALF_PRECISION and inference_device.startswith("cuda"))
            _imgsz = analysis_imgsz if analysis_active else YOLO_IMGSZ_NORMAL
            _conf  = analysis_conf  if analysis_active else YOLO_CONF_NORMAL

            if sv_tracker is not None:
                # ── supervision path: pure detection + external ByteTrack ──
                # model() does NOT update an internal tracker, so imgsz changes
                # between analysis/normal mode no longer corrupt track IDs.
                results = model(
                    frame,
                    classes=yolo_classes,
                    verbose=False,
                    device=inference_device,
                    imgsz=_imgsz,
                    conf=_conf,
                    half=_half,
                    max_det=YOLO_MAX_DET,
                )
                raw_yolo_boxes = results[0].boxes if results and len(results) > 0 else []

                sv_dets = sv.Detections.from_ultralytics(results[0])
                if len(sv_dets) > 0:
                    vehicle_mask = np.isin(sv_dets.class_id, list(VEHICLE_CLASS_IDS))
                    sv_tracked   = sv_tracker.update_with_detections(sv_dets[vehicle_mask])
                else:
                    sv_tracked = sv.Detections.empty()

                boxes = [
                    _SvBox(
                        int(sv_tracked.class_id[i]),
                        float(sv_tracked.confidence[i]),
                        int(sv_tracked.tracker_id[i]) if sv_tracked.tracker_id is not None else None,
                        sv_tracked.xyxy[i],
                    )
                    for i in range(len(sv_tracked))
                ]
            else:
                # ── fallback: YOLO built-in ByteTrack ─────────────────────
                results = model.track(
                    frame,
                    classes=yolo_classes,
                    persist=True,
                    verbose=False,
                    tracker="bytetrack.yaml",
                    device=inference_device,
                    imgsz=_imgsz,
                    conf=_conf,
                    half=_half,
                    max_det=YOLO_MAX_DET,
                )
                raw_yolo_boxes = results[0].boxes if results and len(results) > 0 else []
                boxes = raw_yolo_boxes

            if analysis_active:
                # Gate the ONNX classifier: skip during the startup warmup.
                # After that, activate immediately when scene_is_stopped is True.
                tl_onnx_allowed = frame_idx > STARTUP_WARMUP_FRAMES
                # TL detection always uses raw YOLO boxes (class-9 present when
                # ONNX is not loaded; empty otherwise — ONNX supplies the state).
                raw_light_state, tl_boxes = detect_main_traffic_light(
                    clean_frame,
                    raw_yolo_boxes,
                    stop_line=stop_line,
                    allow_onnx=tl_onnx_allowed,
                )
                stable_light_state, unknown_streak = update_stable_light_state(
                    raw_light_state,
                    light_state_window,
                    stable_light_state,
                    unknown_streak,
                )
                draw_scene_guides(frame, stable_light_state, stop_line)
                draw_traffic_light_boxes(frame, tl_boxes)

            if center_line is not None:
                draw_center_line_guides(frame, center_line)

            created_case_count = 0

            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id not in VEHICLE_CLASS_IDS:
                    continue
                if box.id is None:
                    continue

                track_id = int(box.id[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, frame.shape)
                if x2 <= x1 or y2 <= y1:
                    continue

                state = track_states.get(track_id)
                if state is None:
                    state = TrackState()
                    track_states[track_id] = state
                state.last_seen_frame = frame_idx

                bumper_point = (int((x1 + x2) / 2), y2)
                state.history.append(bumper_point)
                motion_sector, motion_angle_deg, motion_displacement = get_vehicle_motion(
                    state.history
                )
                monitored_motion_lane = get_monitored_motion_lane(motion_angle_deg)
                quick_lane, quick_angle_deg = get_quick_monitored_motion(state.history)
                if monitored_motion_lane is None and quick_lane is not None:
                    monitored_motion_lane = quick_lane
                    if motion_angle_deg is None:
                        motion_angle_deg = quick_angle_deg
                is_monitored_direction = monitored_motion_lane is not None
                oncoming_motion_lane = get_oncoming_motion_lane(motion_angle_deg)
                if oncoming_motion_lane is None and quick_angle_deg is not None:
                    oncoming_motion_lane = get_oncoming_motion_lane(quick_angle_deg)
                    if motion_angle_deg is None:
                        motion_angle_deg = quick_angle_deg
                is_oncoming_direction = oncoming_motion_lane is not None
                direction = (
                    monitored_motion_lane
                    if monitored_motion_lane
                    else oncoming_motion_lane
                    if oncoming_motion_lane
                    else motion_sector
                )

                vehicle_crop = clean_frame[y1:y2, x1:x2]
                bbox_area    = (x2 - x1) * (y2 - y1)
                if vehicle_crop.size > 0:
                    state.last_vehicle_crop = vehicle_crop.copy()
                    remember_plate_crop_candidate(
                        state,
                        frame_idx=frame_idx,
                        vehicle_crop=vehicle_crop,
                        bbox_area=bbox_area,
                        bottom_y=y2,
                    )

                has_good_plate = (
                    state.best_plate_text is not None
                    and state.best_plate_score >= PLATE_OCR_TARGET_SCORE
                )

                if not has_good_plate:
                    # Two sub-modes with independent budgets:
                    #
                    # ── Eager mode (no plate yet): every frame, no direction
                    #    req, min area 10 000, budget 100.  Catches the plate
                    #    while the vehicle is approaching the stop line.
                    #
                    # ── Refine mode (plate found, score too low): every 5 f,
                    #    direction req, min area 14 000, budget 8.  Fine-tunes
                    #    via vote accumulation as the vehicle closes in.
                    #
                    # Budgets are tracked with SEPARATE counters so exhausting
                    # eager mode doesn't also kill refine mode.
                    _eager = state.best_plate_text is None
                    if _eager:
                        _interval = PLATE_OCR_EAGER_INTERVAL
                        _min_area = PLATE_OCR_EAGER_MIN_AREA
                        _attempts = state.plate_eager_attempts
                        _budget   = PLATE_OCR_EAGER_MAX_ATTEMPTS
                    else:
                        _interval = PLATE_OCR_EVERY_N_FRAMES
                        _min_area = PLATE_MIN_BBOX_AREA
                        _attempts = state.plate_ocr_attempts
                        _budget   = PLATE_OCR_MAX_ATTEMPTS_PER_TRACK

                    ocr_interval_ready = (
                        frame_idx - state.last_plate_ocr_frame >= _interval
                    )
                    close_for_plate = bbox_area >= _min_area and (
                        # In eager mode skip the y2 floor — vehicle may still
                        # be far away.  In refine mode keep it to avoid blurry
                        # crops from vehicles at the top of the frame.
                        _eager or y2 >= int(frame.shape[0] * PLATE_MIN_BOTTOM_Y_RATIO)
                    )
                    should_run_plate_ocr = (
                        ocr_interval_ready
                        and close_for_plate
                        and _attempts < _budget
                        # In refine mode only spend cycles on relevant vehicles
                        and (_eager or is_monitored_direction or is_oncoming_direction)
                        and not gpu_guard_active
                    )
                else:
                    should_run_plate_ocr = False
                    _eager = False
                current_side = 0.0
                if analysis_active:
                    current_side = point_side_of_line(bumper_point, stop_line.p1, stop_line.p2)

                if should_run_plate_ocr and vehicle_crop.size > 0:
                    plate_text_now, plate_conf_now, plate_roi_now = plate_recognizer.recognize(
                        vehicle_crop
                    )
                    state.last_plate_ocr_frame = frame_idx
                    state.plate_ocr_attempts += 1
                    if _eager:
                        state.plate_eager_attempts += 1
                    plate_score_now = score_plate_result(
                        plate_text_now, plate_conf_now, plate_roi_now
                    )
                    update_track_plate_memory(
                        state, plate_text_now, plate_conf_now, plate_roi_now, plate_score_now
                    )

                previous_side = state.last_line_side
                crossed_line = False
                if analysis_active and previous_side is not None:
                    crossed_line = crossed_stop_line(
                        previous_side,
                        current_side,
                        approach_sign,
                        STOP_LINE_MARGIN,
                    )
                    state.last_line_side = current_side
                elif analysis_active:
                    line_len = max(
                        1.0,
                        float(
                            np.hypot(
                                float(stop_line.p2[0] - stop_line.p1[0]),
                                float(stop_line.p2[1] - stop_line.p1[1]),
                            )
                        ),
                    )
                    signed_dist_px = (current_side * approach_sign) / line_len
                    if (
                        is_monitored_direction
                        and len(state.history) <= LATE_CROSS_MAX_HISTORY_POINTS
                        and signed_dist_px < -STOP_LINE_MARGIN
                        and signed_dist_px >= -LATE_CROSS_GRACE_PX
                        and y2 >= int(frame.shape[0] * 0.40)
                    ):
                        crossed_line = True
                    state.last_line_side = current_side
                else:
                    state.last_line_side = None

                is_red_light_violation = (
                    analysis_active
                    and crossed_line
                    and stable_light_state == "RED"
                    and is_monitored_direction
                    and stop_line is not None
                )
                center_line_offset_px = None
                if center_line is not None:
                    center_line_offset_px = center_line_signed_offset_px(
                        bumper_point, center_line
                    )

                is_oncoming_lane_candidate = (
                    center_line is not None
                    and is_oncoming_direction
                    and not is_monitored_direction
                    and bbox_area >= ONCOMING_MIN_BBOX_AREA
                    and y2 >= int(frame.shape[0] * ONCOMING_MIN_BOTTOM_Y_RATIO)
                    and center_line_offset_px is not None
                    and center_line_offset_px >= CENTER_LINE_RIGHT_MARGIN_PX
                )
                if is_oncoming_lane_candidate:
                    state.oncoming_confirm_frames += 1
                else:
                    state.oncoming_confirm_frames = 0

                is_oncoming_lane_violation = (
                    is_oncoming_lane_candidate
                    and state.oncoming_confirm_frames >= ONCOMING_CONFIRM_FRAMES
                )
                if is_oncoming_lane_violation:
                    if state.oncoming_pending_since_frame is None:
                        state.oncoming_pending_since_frame = frame_idx
                    if (
                        state.deferred_violation is None
                        and state.case_id is None
                        and (
                            frame_idx
                            - recent_case_frames.get((track_id, "oncoming_lane"), -999999)
                            > CASE_RECREATE_COOLDOWN_FRAMES
                        )
                    ):
                        reserved_case_id, reserved_case_dir, reserved_manifest_path = (
                            allocate_case_paths(track_id)
                        )
                        state.deferred_violation = DeferredViolationCapture(
                            case_id=reserved_case_id,
                            case_dir=reserved_case_dir,
                            manifest_path=reserved_manifest_path,
                            created_at_utc=now_utc_iso(),
                            violation_type="oncoming_lane",
                            violation_label="ONCOMING-LANE VIOLATION",
                            evidence_frame=clean_frame.copy(),
                            bbox=(x1, y1, x2, y2),
                            evidence_point=bumper_point,
                            direction=direction,
                            motion_angle_deg=motion_angle_deg,
                            monitored_motion_lane=monitored_motion_lane,
                            oncoming_motion_lane=oncoming_motion_lane,
                            center_line=clone_center_line(center_line),
                            center_line_offset_px=center_line_offset_px,
                            violation_point_type="center_line_right_side",
                            stream_meta=dict(stream_meta)
                            if isinstance(stream_meta, dict)
                            else stream_meta,
                            started_frame_idx=frame_idx,
                        )
                        evidence_recorder.start_event(
                            case_id=reserved_case_id,
                            case_dir=reserved_case_dir,
                            manifest_path=reserved_manifest_path,
                            target_post_frames=None,
                        )
                        print(
                            f"[HOLD] {reserved_case_id} | type=oncoming_lane | track={track_id} | waiting_for_track_exit"
                        )
                else:
                    state.oncoming_pending_since_frame = None

                best_text, best_conf, best_roi, best_score = get_best_track_plate(state)
                red_light_case_locked = (
                    frame_idx
                    - recent_case_frames.get((track_id, "red_light"), -999999)
                    <= CASE_RECREATE_COOLDOWN_FRAMES
                )

                if (
                    is_red_light_violation
                    and state.case_id is None
                    and not red_light_case_locked
                ):
                    case_id, plate_text, case_dir, manifest_path = save_violation_case(
                        frame=clean_frame,
                        track_id=track_id,
                        bbox=(x1, y1, x2, y2),
                        direction=direction,
                        motion_angle_deg=motion_angle_deg,
                        monitored_motion_lane=monitored_motion_lane,
                        plate_recognizer=plate_recognizer,
                        evidence_point=bumper_point,
                        violation_type="red_light",
                        violation_label="RED-LIGHT VIOLATION",
                        stable_light_state=stable_light_state,
                        raw_light_state=raw_light_state,
                        stop_line=stop_line,
                        plate_hint_text=best_text,
                        plate_hint_conf=best_conf,
                        plate_hint_roi=best_roi,
                        stream_meta=stream_meta,
                    )
                    state.case_id = case_id
                    state.case_violation_type = "red_light"
                    recent_case_frames[(track_id, "red_light")] = frame_idx
                    evidence_recorder.start_event(case_id, case_dir, manifest_path)
                    case_store.upsert_case_from_manifest(manifest_path, case_dir)
                    created_case_count += 1
                    print(
                        f"[CASE] {case_id} | type=red_light | track={track_id} | dir={direction} | plate={plate_text}"
                    )

                color = (0, 255, 0)
                if is_oncoming_direction:
                    color = (0, 140, 255)
                elif not is_monitored_direction:
                    color = (0, 215, 255)
                if state.deferred_violation is not None and state.case_id is None:
                    color = (0, 128, 255)
                if state.case_id is not None:
                    color = (0, 0, 255)

                previous_point = None
                for point in state.history:
                    if previous_point is not None:
                        cv2.line(frame, previous_point, point, (255, 0, 255), 2)
                    previous_point = point

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, bumper_point, 4, color, -1)

                label = f"ID:{track_id} {direction}"
                if motion_angle_deg is not None:
                    label += f" {motion_angle_deg:.0f}deg"
                if crossed_line:
                    label += " CROSS"
                if is_oncoming_lane_candidate:
                    label += f" ONC:{state.oncoming_confirm_frames}/{ONCOMING_CONFIRM_FRAMES}"
                if state.case_id is None and state.deferred_violation is not None:
                    label += " HELD"
                    label += f":{frame_idx - state.deferred_violation.started_frame_idx}f"
                    if best_score > 0.0:
                        label += f" PS:{best_score:.2f}"
                if center_line_offset_px is not None:
                    label += f" dx:{center_line_offset_px:.0f}"
                if state.case_id is not None:
                    label += f" CASE:{state.case_violation_type}"
                if best_text:
                    label += f" PL:{best_text}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                )

            deferred_send_ids = [
                tid
                for tid, state in track_states.items()
                if state.deferred_violation is not None
                and state.case_id is None
                and frame_idx - state.last_seen_frame >= DEFERRED_SEND_AFTER_MISSING_FRAMES
            ]
            for tid in deferred_send_ids:
                state = track_states.get(tid)
                if state is None or state.deferred_violation is None:
                    continue
                deferred = state.deferred_violation
                best_text, best_conf, best_roi, _ = run_post_exit_plate_ocr(
                    state,
                    plate_recognizer=plate_recognizer,
                    current_frame_idx=frame_idx,
                    track_id=tid,
                )
                case_id, plate_text, case_dir, manifest_path = save_violation_case(
                    frame=deferred.evidence_frame,
                    track_id=tid,
                    bbox=deferred.bbox,
                    direction=deferred.direction,
                    motion_angle_deg=deferred.motion_angle_deg,
                    monitored_motion_lane=deferred.monitored_motion_lane,
                    plate_recognizer=plate_recognizer,
                    evidence_point=deferred.evidence_point,
                    violation_type=deferred.violation_type,
                    violation_label=deferred.violation_label,
                    oncoming_motion_lane=deferred.oncoming_motion_lane,
                    center_line=deferred.center_line,
                    center_line_offset_px=deferred.center_line_offset_px,
                    violation_point_type=deferred.violation_point_type,
                    plate_hint_text=best_text,
                    plate_hint_conf=best_conf,
                    plate_hint_roi=best_roi,
                    ocr_vehicle_crop=state.last_vehicle_crop,
                    stream_meta=deferred.stream_meta,
                    created_at_utc=deferred.created_at_utc,
                    case_id=deferred.case_id,
                    case_dir=deferred.case_dir,
                    manifest_path=deferred.manifest_path,
                )
                state.case_id = case_id
                state.case_violation_type = deferred.violation_type
                state.deferred_violation = None
                state.oncoming_pending_since_frame = None
                recent_case_frames[(tid, deferred.violation_type)] = frame_idx
                finalized_event = evidence_recorder.finalize_event(case_id)
                case_store.upsert_case_from_manifest(manifest_path, case_dir)
                created_case_count += 1
                print(
                    f"[CASE] {case_id} | type={deferred.violation_type} | track={tid} | sent_after_exit=YES | plate={plate_text}"
                )
                if finalized_event is not None:
                    _, video_path = finalized_event
                    print(f"[VIDEO] {case_id} -> {video_path}")

            stale_track_ids = [
                tid
                for tid, state in track_states.items()
                if frame_idx - state.last_seen_frame > TRACK_MAX_AGE_FRAMES
            ]
            for tid in stale_track_ids:
                del track_states[tid]
            recent_case_frames = {
                key: last_frame
                for key, last_frame in recent_case_frames.items()
                if frame_idx - last_frame <= CASE_RECREATE_COOLDOWN_FRAMES
            }

            finalized_events = evidence_recorder.finalize_ready_events()
            for case_id, video_path in finalized_events:
                case_dir = os.path.join(CASES_DIR, case_id)
                manifest_path = os.path.join(case_dir, "manifest.json")
                case_store.upsert_case_from_manifest(manifest_path, case_dir)
                print(f"[VIDEO] {case_id} -> {video_path}")

            cv2.putText(
                frame,
                f"TL raw:{raw_light_state} stable:{stable_light_state}",
                (24, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"tracks:{len(track_states)} new_cases:{created_case_count}",
                (24, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                (
                    f"line:{stop_line.p1}->{stop_line.p2}"
                    f" src:{stop_line.source} monitor:{monitored_motion_intervals_label()}"
                )
                if analysis_active
                else f"line:inactive(scene-moving) monitor:{monitored_motion_intervals_label()}",
                (24, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                (
                    f"centerline:{center_line.left_p1}->{center_line.left_p2}"
                    f" | {center_line.right_p1}->{center_line.right_p2}"
                    f" src:{center_line.source} misses:{center_line.misses} "
                    f"toward:{oncoming_motion_intervals_label()}"
                )
                if center_line is not None
                else f"centerline:unavailable toward:{oncoming_motion_intervals_label()}",
                (24, 174),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            _onnx_status = "WARMUP" if frame_idx <= STARTUP_WARMUP_FRAMES else "ON"
            cv2.putText(
                frame,
                (
                    f"scene:{'STOPPED' if scene_is_stopped else 'MOVING'} "
                    f"active:{'YES' if analysis_active else 'NO'} hold:{analysis_hold_frames} "
                    f"onnx:{_onnx_status} "
                    f"meanDiff:{scene_mean_diff:.2f} changed:{scene_changed_ratio * 100.0:.1f}%"
                ),
                (24, 146),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                (
                    f"pending_video_events:{evidence_recorder.pending_count()} "
                    f"gpu_guard:{'ON' if gpu_guard_active else 'OFF'} "
                    f"gpu:{(f'{gpu_util_pct:.0f}%' if gpu_util_pct is not None else 'n/a')} "
                    f"vram:{(f'{gpu_vram_ratio * 100.0:.0f}%' if gpu_vram_ratio is not None else 'n/a')}"
                ),
                (24, 118),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            if preview_available:
                try:
                    cv2.imshow("Violation Detector - PC2", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    preview_available = False
                    print("[PREVIEW] cv2.imshow failed, preview disabled.")

    finally:
        deferred_shutdown_ids = [
            tid
            for tid, state in track_states.items()
            if state.deferred_violation is not None and state.case_id is None
        ]
        for tid in deferred_shutdown_ids:
            state = track_states.get(tid)
            if state is None or state.deferred_violation is None:
                continue
            deferred = state.deferred_violation
            best_text, best_conf, best_roi, _ = run_post_exit_plate_ocr(
                state,
                plate_recognizer=plate_recognizer,
                current_frame_idx=frame_idx,
                track_id=tid,
            )
            case_id, plate_text, case_dir, manifest_path = save_violation_case(
                frame=deferred.evidence_frame,
                track_id=tid,
                bbox=deferred.bbox,
                direction=deferred.direction,
                motion_angle_deg=deferred.motion_angle_deg,
                monitored_motion_lane=deferred.monitored_motion_lane,
                plate_recognizer=plate_recognizer,
                evidence_point=deferred.evidence_point,
                violation_type=deferred.violation_type,
                violation_label=deferred.violation_label,
                oncoming_motion_lane=deferred.oncoming_motion_lane,
                center_line=deferred.center_line,
                center_line_offset_px=deferred.center_line_offset_px,
                violation_point_type=deferred.violation_point_type,
                plate_hint_text=best_text,
                plate_hint_conf=best_conf,
                plate_hint_roi=best_roi,
                ocr_vehicle_crop=state.last_vehicle_crop,
                stream_meta=deferred.stream_meta,
                created_at_utc=deferred.created_at_utc,
                case_id=deferred.case_id,
                case_dir=deferred.case_dir,
                manifest_path=deferred.manifest_path,
            )
            state.case_id = case_id
            state.case_violation_type = deferred.violation_type
            state.deferred_violation = None
            case_store.upsert_case_from_manifest(manifest_path, case_dir)
            print(
                f"[CASE-FINAL] {case_id} | type={deferred.violation_type} | track={tid} | shutdown_flush=YES | plate={plate_text}"
            )
        final_videos = evidence_recorder.finalize_all_events()
        for case_id, video_path in final_videos:
            case_dir = os.path.join(CASES_DIR, case_id)
            manifest_path = os.path.join(case_dir, "manifest.json")
            case_store.upsert_case_from_manifest(manifest_path, case_dir)
            print(f"[VIDEO-FINAL] {case_id} -> {video_path}")
        if preview_available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        socket.close()
        context.term()


if __name__ == "__main__":
    main()
