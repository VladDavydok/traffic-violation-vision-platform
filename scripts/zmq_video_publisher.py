import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import zmq


def publish_video(
    clip_path: str,
    address: str,
    *,
    bind: bool = True,
    fps: Optional[float] = None,
    jpeg_quality: int = 90,
    topic: bytes = b"",
    warmup_sec: float = 0.5,
) -> Dict[str, float]:
    clip = Path(clip_path)
    if not clip.exists():
        raise FileNotFoundError(str(clip))

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {clip}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    target_fps = float(fps or source_fps or 30.0)
    frame_delay = 1.0 / max(target_fps, 0.001)

    context = zmq.Context.instance()
    socket = context.socket(zmq.PUB)
    if bind:
        socket.bind(address)
    else:
        socket.connect(address)

    time.sleep(max(0.0, warmup_sec))
    start = time.perf_counter()
    frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            encoded_ok, encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
            )
            if not encoded_ok:
                continue

            meta = {
                "clip": clip.name,
                "frame_index": frames,
                "source_fps": source_fps,
                "published_at_unix": time.time(),
            }
            parts = [encoded.tobytes(), json.dumps(meta, separators=(",", ":")).encode("utf-8")]
            if topic:
                parts.insert(0, topic)
            socket.send_multipart(parts)
            frames += 1
            time.sleep(frame_delay)
    finally:
        cap.release()
        socket.close(linger=0)

    elapsed = time.perf_counter() - start
    return {
        "frames": float(frames),
        "elapsed_sec": elapsed,
        "publish_fps": frames / elapsed if elapsed > 0 else 0.0,
        "source_fps": source_fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish a video file as JPEG frames over ZMQ PUB.")
    parser.add_argument("clip", help="Path to a video clip")
    parser.add_argument("--address", default="tcp://127.0.0.1:5555")
    parser.add_argument("--connect", action="store_true", help="Connect instead of bind")
    parser.add_argument("--fps", type=float, default=None, help="Override publish FPS")
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--warmup-sec", type=float, default=0.5)
    args = parser.parse_args()

    stats = publish_video(
        args.clip,
        args.address,
        bind=not args.connect,
        fps=args.fps,
        jpeg_quality=args.jpeg_quality,
        warmup_sec=args.warmup_sec,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
