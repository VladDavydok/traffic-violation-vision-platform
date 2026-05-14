import argparse
import json
import os
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import zmq


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)


def default_zmq_address() -> str:
    load_env_file(PROJECT_ROOT / ".env.detector")
    if os.getenv("ZMQ_SUB_ADDRESS"):
        return os.environ["ZMQ_SUB_ADDRESS"]
    edge_ip = os.getenv("EDGE_NODE_IP", "127.0.0.1")
    edge_port = os.getenv("EDGE_NODE_PORT", "5555")
    return f"tcp://{edge_ip}:{edge_port}"


def decode_zmq_message(parts) -> Tuple[Optional[np.ndarray], Optional[dict]]:
    if not parts:
        return None, None

    frame_bytes = parts[0]
    meta_bytes = parts[1] if len(parts) >= 2 else None

    frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    # Optional support for PUB messages with a topic prefix:
    # [topic, jpg_bytes, metadata_json]
    if frame is None and len(parts) >= 2:
        frame_bytes = parts[1]
        meta_bytes = parts[2] if len(parts) >= 3 else None
        frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    meta = None
    if meta_bytes:
        try:
            parsed = json.loads(meta_bytes.decode("utf-8"))
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            meta = None

    return frame, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 10 seconds from the detector ZMQ video stream.")
    parser.add_argument(
        "--address",
        default=default_zmq_address(),
        help="ZMQ PUB address; defaults to ZMQ_SUB_ADDRESS from .env.detector",
    )
    parser.add_argument("--output", default="dataset_e2e/clip_001.mp4", help="Output .mp4 path")
    parser.add_argument("--seconds", type=float, default=10.0, help="Recording duration")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video FPS")
    parser.add_argument("--topic", default="", help="Optional ZMQ subscription topic")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="Timeout waiting for first frame")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.connect(args.address)
    socket.setsockopt(zmq.SUBSCRIBE, args.topic.encode("utf-8"))

    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)

    writer = None
    input_frame_count = 0
    output_frame_count = 0
    started_at = None
    last_meta = None
    last_frame = None

    print(f"Waiting for ZMQ frames from {args.address}")
    print(f"Recording {args.seconds:.1f}s to {output_path}")

    try:
        while True:
            timeout = args.timeout_ms if started_at is None else 1000
            events = dict(poller.poll(timeout))
            if socket not in events:
                if started_at is None:
                    raise TimeoutError(
                        f"No ZMQ frames received within {args.timeout_ms} ms from {args.address}. "
                        "Check that the CARLA/edge publisher is running and that this address matches "
                        "ZMQ_SUB_ADDRESS in .env.detector."
                    )
                continue

            parts = socket.recv_multipart()
            frame, meta = decode_zmq_message(parts)
            if frame is None:
                continue

            if writer is None:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, args.fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create video writer for {output_path}")
                started_at = time.perf_counter()

            input_frame_count += 1
            last_frame = frame
            last_meta = meta or last_meta
            elapsed = time.perf_counter() - started_at

            # Keep playback duration equal to wall-clock recording duration.
            # If the incoming stream is slower than output FPS, duplicate the
            # latest frame. If it is faster, naturally skip surplus frames.
            target_output_frames = min(
                int(round(elapsed * args.fps)) + 1,
                int(round(args.seconds * args.fps)),
            )
            while output_frame_count < target_output_frames:
                writer.write(frame)
                output_frame_count += 1

            if elapsed >= args.seconds:
                break
    finally:
        if writer is not None and started_at is not None and last_frame is not None:
            target_total_frames = int(round(args.seconds * args.fps))
            while output_frame_count < target_total_frames:
                writer.write(last_frame)
                output_frame_count += 1
        if writer is not None:
            writer.release()
        socket.close(linger=0)

    elapsed = max(0.001, time.perf_counter() - (started_at or time.perf_counter()))
    print(f"Saved {output_path}")
    print(f"Input frames: {input_frame_count}, measured input FPS: {input_frame_count / elapsed:.2f}")
    print(f"Output frames: {output_frame_count}, output FPS: {args.fps:.2f}")
    if last_meta:
        print(f"Last metadata: {json.dumps(last_meta, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
