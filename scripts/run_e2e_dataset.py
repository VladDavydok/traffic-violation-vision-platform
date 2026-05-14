import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from zmq_video_publisher import publish_video


def normalize_plate(value: Optional[str]) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(
                min(
                    prev[j] + 1,
                    curr[j - 1] + 1,
                    prev[j - 1] + (0 if ca == cb else 1),
                )
            )
        prev = curr
    return prev[-1]


def char_accuracy(expected: str, predicted: str) -> float:
    expected = normalize_plate(expected)
    predicted = normalize_plate(predicted)
    if not expected:
        return 1.0 if not predicted else 0.0
    distance = levenshtein(expected, predicted)
    return max(0.0, 1.0 - distance / float(len(expected)))


def load_ground_truth(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"clip", "expected_violation_type", "expected_plate", "lighting_condition", "notes"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"ground_truth.csv missing columns: {sorted(missing)}")
        return list(reader)


def iter_manifests(cases_dir: Path) -> Iterable[Path]:
    if not cases_dir.exists():
        return []
    return cases_dir.glob("*/manifest.json")


def read_manifest(path: Path) -> Optional[Dict]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def parse_time(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def collect_new_manifests(cases_dir: Path, known: set) -> List[Tuple[Path, Dict]]:
    found = []
    for path in iter_manifests(cases_dir):
        if str(path) in known:
            continue
        manifest = read_manifest(path)
        if manifest is not None:
            found.append((path, manifest))
    found.sort(key=lambda item: item[0].stat().st_mtime)
    return found


def expected_is_none(value: str) -> bool:
    return str(value or "").strip().lower() in {"", "none", "no_violation", "negative"}


def classify_row(expected_type: str, predicted_type: Optional[str]) -> Tuple[int, int, int]:
    expected_none = expected_is_none(expected_type)
    predicted_none = expected_is_none(predicted_type or "")
    if expected_none and predicted_none:
        return 0, 0, 0
    if not expected_none and predicted_type == expected_type:
        return 1, 0, 0
    if expected_none and not predicted_none:
        return 0, 1, 0
    if not expected_none and predicted_none:
        return 0, 0, 1
    return 0, 1, 1


def compute_summary(rows: List[Dict[str, object]]) -> Dict[str, object]:
    by_type: Dict[str, Dict[str, int]] = {}
    for row in rows:
        expected_type = str(row["expected_violation_type"] or "none")
        if expected_is_none(expected_type):
            continue
        stats = by_type.setdefault(expected_type, {"tp": 0, "fp": 0, "fn": 0})
        stats["tp"] += int(row["tp"])
        stats["fp"] += int(row["fp"])
        stats["fn"] += int(row["fn"])

    metrics = {}
    for violation_type, stats in by_type.items():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[violation_type] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    plate_rows = [row for row in rows if normalize_plate(str(row["expected_plate"]))]
    exact = [float(row["exact_plate_match"]) for row in plate_rows]
    char_scores = [float(row["char_accuracy"]) for row in plate_rows]
    return {
        "violation_types": metrics,
        "ocr": {
            "samples": len(plate_rows),
            "exact_accuracy": sum(exact) / len(exact) if exact else 0.0,
            "character_accuracy": sum(char_scores) / len(char_scores) if char_scores else 0.0,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detector against a CSV-described clip dataset.")
    parser.add_argument("dataset_dir", help="Directory containing clips and ground_truth.csv")
    parser.add_argument("--cases-dir", default="violations/cases", help="Directory where detector writes cases")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--zmq-address", default="tcp://127.0.0.1:5555")
    parser.add_argument("--detector-command", default="", help="Optional detector command to start before publishing")
    parser.add_argument("--publish-fps", type=float, default=None)
    parser.add_argument("--settle-sec", type=float, default=2.0)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    ground_truth_path = dataset_dir / "ground_truth.csv"
    rows = load_ground_truth(ground_truth_path)
    cases_dir = Path(args.cases_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    detector_proc = None
    if args.detector_command:
        env = os.environ.copy()
        env.setdefault("ZMQ_SUB_ADDRESS", args.zmq_address)
        detector_proc = subprocess.Popen(args.detector_command, shell=True, env=env)
        time.sleep(3.0)

    known = {str(path) for path in iter_manifests(cases_dir)}
    output_rows: List[Dict[str, object]] = []

    try:
        for gt in rows:
            clip_path = dataset_dir / gt["clip"]
            start = time.perf_counter()
            publish_stats = publish_video(str(clip_path), args.zmq_address, bind=True, fps=args.publish_fps)
            time.sleep(max(0.0, args.settle_sec))
            new_manifests = collect_new_manifests(cases_dir, known)
            known.update(str(path) for path, _manifest in new_manifests)

            manifest = new_manifests[-1][1] if new_manifests else {}
            predicted_type = manifest.get("violation_type")
            predicted_plate = manifest.get("plate_text") or manifest.get("plate_text_effective") or ""
            tp, fp, fn = classify_row(gt["expected_violation_type"], predicted_type)
            exact_plate = int(normalize_plate(gt["expected_plate"]) == normalize_plate(predicted_plate))
            created_at = parse_time(manifest.get("created_at_utc"))
            now = datetime.now(timezone.utc)
            latency_ms = (now - created_at).total_seconds() * 1000.0 if created_at else None

            output_rows.append(
                {
                    "clip": gt["clip"],
                    "expected_violation_type": gt["expected_violation_type"],
                    "predicted_violation_type": predicted_type or "",
                    "expected_plate": gt["expected_plate"],
                    "predicted_plate": predicted_plate,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "exact_plate_match": exact_plate,
                    "char_accuracy": char_accuracy(gt["expected_plate"], str(predicted_plate)),
                    "processing_fps": publish_stats["publish_fps"],
                    "case_latency_ms": latency_ms if latency_ms is not None else "",
                }
            )
            elapsed = time.perf_counter() - start
            print(f"{gt['clip']}: published {int(publish_stats['frames'])} frames in {elapsed:.2f}s")
    finally:
        if detector_proc is not None:
            detector_proc.terminate()
            try:
                detector_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                detector_proc.kill()

    results_path = reports_dir / "test_results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "clip",
            "expected_violation_type",
            "predicted_violation_type",
            "expected_plate",
            "predicted_plate",
            "tp",
            "fp",
            "fn",
            "exact_plate_match",
            "char_accuracy",
            "processing_fps",
            "case_latency_ms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    summary = compute_summary(output_rows)
    (reports_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {results_path} and {reports_dir / 'summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
