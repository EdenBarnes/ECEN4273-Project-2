import argparse
import time

import cv2
from ultralytics import YOLO

def process_video(weights_path: str, source: str | int, output_path: str | None,
                  conf: float = 0.25, live_stream: bool = False):
    """Run object detection on an .mp4 file or live camera stream."""
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(source)  # Path to .mp4, or 0 for webcam

    writer = None
    if not live_stream and output_path:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps_avg = None
    frames = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        start = time.perf_counter()
        results = model.predict(frame, conf=conf, verbose=False)
        annotated = results[0].plot()  # Draws boxes, labels, and confidences

        # Smoothed frames-per-second estimate, drawn in the top-left corner
        frame_fps = 1.0 / max(time.perf_counter() - start, 1e-6)
        fps_avg = frame_fps if fps_avg is None else 0.9 * fps_avg + 0.1 * frame_fps
        cv2.putText(annotated, f"FPS: {fps_avg:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        frames += 1
        if live_stream:
            cv2.imshow("Object Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        elif writer:
            writer.write(annotated)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Processed {frames} frames (average {fps_avg or 0:.1f} FPS).")
    if output_path and not live_stream:
        print(f"Annotated video saved to: {output_path}")


def parse_args() -> argparse.Namespace:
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
    args = parser.parse_args()
    if not args.live and not args.source:
        parser.error("provide --source <video.mp4> or use --live")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.live:
        process_video(args.weights, args.camera, None, args.conf, live_stream=True)
    else:
        process_video(args.weights, args.source, args.output, args.conf)
