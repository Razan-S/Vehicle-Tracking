import argparse
import cv2
import time
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv7 batch vs per-frame tracking benchmark + visualization")
    parser.add_argument("--video", type=str, default="video/short/output.mp4", help="Path to input video (relative to repo root or absolute)")
    parser.add_argument("--weights", type=str, default="yolov7.pt", help="Path to YOLOv7 weights (relative to repo root or absolute)")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to process (max)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size used by model.process for list inputs")
    parser.add_argument("--tracker", type=str, default="ocsort", choices=["boosttrack", "botsort", "hybridsort", "strongsort", "deepocsort", "bytetrack", "ocsort"], help="Tracking algorithm to use")
    parser.add_argument("--no-track", dest="track", action="store_false", help="Disable tracking (detection only)")
    parser.add_argument("--compare", dest="compare", action="store_true", help="Also run per-frame processing for timing comparison")
    parser.add_argument("--out", type=str, default="perf/output_tracked.mp4", help="Output path for visualization MP4")
    parser.add_argument("--warmup", type=int, default=4, help="Warmup frames (no tracking) before timing")
    parser.add_argument("--sleep", type=float, default=2.0, help="Pause after warmup (seconds)")
    parser.set_defaults(track=True, compare=True)
    return parser.parse_args()


def resolve_path(root: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def load_frames(cap: cv2.VideoCapture, limit: int):
    frames = []
    while len(frames) < limit:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    return frames


def time_process(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    end = time.perf_counter()
    return result, end - start


def draw_tracks_factory(width: int, height: int):
    def draw_tracks(frame, tracks):
        if tracks is None or len(tracks) == 0:
            return frame
        for t in tracks:
            try:
                x1, y1, x2, y2 = map(int, t[:4])
                track_id = int(t[4]) if len(t) > 4 else -1
            except Exception:
                continue
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(frame, f"ID {track_id}", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        return frame
    return draw_tracks


def benchmark(model, frames, track: bool, batch_size: int, compare: bool):
    def process_batch(fs):
        return model.process(fs, track=track, batch_size=batch_size)

    def process_frame(fs):
        results = []
        for f in fs:
            results.append(model.process(f, track=track))
        return results

    print("Starting performance test...")
    batch_results, batch_time = time_process(process_batch, frames)
    print(f"Batch processing time for {len(frames)} frames: {batch_time:.2f} seconds")
    print(f"Average time per frame (batch): {batch_time / max(1, len(frames)):.4f} seconds")

    frame_results = []
    frame_time = 0.0
    if compare:
        frame_results, frame_time = time_process(process_frame, frames)
        print(f"Frame-by-frame processing time for {len(frames)} frames: {frame_time:.2f} seconds")
        print(f"Average time per frame (frame-by-frame): {frame_time / max(1, len(frames)):.4f} seconds")

        if len(batch_results) == len(frame_results) == len(frames):
            print("Sanity check passed: result lengths match input frames.")
        else:
            print("Warning: result lengths do not match input frames.")

    return batch_results, batch_time, frame_results, frame_time


def render_video(out_path: Path, fps: float, frames, tracks_per_frame):
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    draw_tracks = draw_tracks_factory(width, height)
    try:
        for f, tracks in zip(frames, tracks_per_frame):
            frame = f.copy()
            frame = draw_tracks(frame, tracks)
            writer.write(frame)
    finally:
        writer.release()
    print(f"Wrote tracked visualization to: {out_path}")


def main():
    args = parse_args()

    # Add repo root to path to import YoloV7Model
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from YoloV7Model import YoloV7Model

    video_path = resolve_path(root, args.video)
    weights_path = resolve_path(root, args.weights)
    out_path = resolve_path(root, args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        print(f"Error: Video not found at: {video_path}")
        return 1
    if not weights_path.exists():
        print(f"Error: Model weights not found at: {weights_path}")
        return 1

    print(f"Video: {video_path}")
    print(f"Weights: {weights_path}")
    print(f"Frames to process: {args.frames}")
    print(f"Tracking: {'ON' if args.track else 'OFF'} | Algorithm: {args.tracker} | Batch size: {args.batch_size}")

    model = YoloV7Model(str(weights_path), tracker_name=args.tracker)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: failed to open video at: {video_path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = load_frames(cap, args.frames)
    cap.release()

    print(f"Total frames loaded: {len(frames)}")
    if len(frames) == 0:
        print("Error: no frames read from the video. Aborting.")
        return 1

    # Warm-up without tracking to prime the model
    warmup_n = min(args.warmup or 10, len(frames))
    if warmup_n > 0:
        _ = model.process(frames[:warmup_n], track=False)
        if args.sleep > 0:
            time.sleep(args.sleep)

    batch_results, batch_time, frame_results, frame_time = benchmark(
        model, frames, track=args.track, batch_size=args.batch_size, compare=args.compare
    )

    print("\n=== Summary ===")
    print(f"Batch processing: {batch_time:.2f} seconds for {len(frames)} frames ({(batch_time / max(1, len(frames))):.4f} s/frame)")
    if args.compare:
        print(f"Frame-by-frame processing: {frame_time:.2f} seconds for {len(frames)} frames ({(frame_time / max(1, len(frames))):.4f} s/frame)")
    print("================\n")

    if args.track and len(batch_results) == len(frames):
        render_video(out_path, fps, frames, batch_results)
    else:
        print("Skipping render: tracking off or results length mismatch.")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())