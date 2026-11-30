"""Unit tests for detect_video.py (FPS counter, command line, video loop)."""

import cv2
import numpy as np
import pytest

import detect_video


def test_smooth_fps_first_frame_uses_raw_value():
    assert detect_video.smooth_fps(None, 0.02) == pytest.approx(50.0)


def test_smooth_fps_moves_slowly_toward_new_value():
    fps = detect_video.smooth_fps(50.0, 0.01)  # current frame = 100 FPS
    assert fps == pytest.approx(0.9 * 50 + 0.1 * 100)


def test_smooth_fps_handles_zero_frame_time():
    assert detect_video.smooth_fps(None, 0.0) > 0


def test_draw_fps_changes_the_frame():
    frame = np.zeros((60, 200, 3), dtype=np.uint8)
    detect_video.draw_fps(frame, 42.0)
    assert frame.any()


def test_parse_args_requires_source_or_live():
    with pytest.raises(SystemExit):
        detect_video.parse_args([])


def test_parse_args_file_mode():
    args = detect_video.parse_args(["--source", "in.mp4", "--output", "out.mp4"])
    assert args.source == "in.mp4"
    assert args.output == "out.mp4"
    assert args.live is False
    assert args.weights == "weights/coco_frozen.pt"


def test_parse_args_live_mode():
    args = detect_video.parse_args(["--live", "--camera", "1"])
    assert args.live is True
    assert args.camera == 1


def test_process_video_writes_every_frame(tiny_video, tmp_path, fake_model):
    output = tmp_path / "out.mp4"
    frames = detect_video.process_video("unused.pt", str(tiny_video), str(output),
                                        model=fake_model)
    assert frames == 12
    assert fake_model.calls == 12
    cap = cv2.VideoCapture(str(output))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 64
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 48
    cap.release()


def test_process_video_rejects_missing_input(tmp_path, fake_model):
    with pytest.raises(RuntimeError):
        detect_video.process_video("unused.pt", str(tmp_path / "missing.mp4"),
                                   str(tmp_path / "out.mp4"), model=fake_model)
