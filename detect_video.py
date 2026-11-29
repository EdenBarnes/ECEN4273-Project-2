"""Detect Daleks, lightsabers, cats, dogs and people in video.

Two modes:

* File mode (required): read an .mp4 and write an annotated .mp4.
* Live mode (real-time A option): read a camera stream and show the
  annotated frames on screen in real time.
"""

import argparse
import time

import cv2


def smooth_fps(previous: float | None, frame_seconds: float, weight: float = 0.1) -> float:
    """Update an exponentially smoothed frames-per-second estimate.

    Args:
        previous: The previous smoothed FPS, or None for the first frame.
        frame_seconds: Time spent processing the current frame, in seconds.
        weight: How much the current frame contributes (0-1).

    Returns:
        The new smoothed FPS value.
    """
    current = 1.0 / max(frame_seconds, 1e-6)
    if previous is None:
        return current
    return (1 - weight) * previous + weight * current


def draw_fps(frame, fps: float) -> None:
    """Draw the FPS counter in the top-left corner of a frame (in place).

    The text has a black outline so it stays readable on any background.
    """
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)


def process_video(weights_path: str, source: str | int, output_path: str | None,
                  conf: float = 0.25, live_stream: bool = False, model=None) -> int:
    """Run object detection on an .mp4 file or a live camera stream.

    Args:
        weights_path: Trained weights file (.pt).
        source: Path to an .mp4 file, or a camera index (e.g. 0) for live mode.
        output_path: Where to write the annotated .mp4 (file mode only).
        conf: Minimum confidence for a detection to be drawn.
        live_stream: True to display frames on screen instead of writing a file.
        model: Optional already-loaded model object with a ``predict`` method
            (used by tests); if None, the model is loaded from ``weights_path``.

    Returns:
        The number of frames processed.
    """
    if model is None:
        from ultralytics import YOLO  # imported here so the CLI and tests load fast
        model = YOLO(weights_path)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if not live_stream and output_path:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    fps_avg = None
    frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            start = time.perf_counter()
            results = model.predict(frame, conf=conf, verbose=False)
            annotated = results[0].plot()  # Draws boxes, labels, and confidences
            fps_avg = smooth_fps(fps_avg, time.perf_counter() - start)
            draw_fps(annotated, fps_avg)

            frames += 1
            if live_stream:
                cv2.imshow("Object Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif writer:
                writer.write(annotated)
    finally:
        cap.release()
        if writer:
            writer.release()
        if live_stream:
            cv2.destroyAllWindows()

    print(f"Processed {frames} frames (average {fps_avg or 0:.1f} FPS).")
    if writer:
        print(f"Annotated video saved to: {output_path}")
    return frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for video detection."""
    parser = argparse.ArgumentParser(
        description="Detect Daleks, lightsabers, cats, dogs, and people in video."
    )
    parser.add_argument("--weights", default="weights/coco_frozen.pt",
                        help="Trained weights file (default: weights/coco_frozen.pt).")
    parser.add_argument("--source", default=None,
                        help="Input .mp4 file (file mode).")
    parser.add_argument("--output", default="output.mp4",
                        help="Output .mp4 file for file mode (default: output.mp4).")
    parser.add_argument("--live", action="store_true",
                        help="Real-time mode: read from a camera and display to screen.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index for live mode (default: 0).")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25).")
    args = parser.parse_args(argv)
    if not args.live and not args.source:
        parser.error("provide --source <video.mp4> or use --live")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.live:
        process_video(args.weights, args.camera, None, args.conf, live_stream=True)
    else:
        process_video(args.weights, args.source, args.output, args.conf)
