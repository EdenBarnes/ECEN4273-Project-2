"""Shared pytest fixtures for the project tests."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class FakeResult:
    """Stands in for an Ultralytics ``Results`` object."""

    def __init__(self, frame):
        self.frame = frame

    def plot(self):
        """Return a copy of the frame with a box drawn on it."""
        annotated = self.frame.copy()
        cv2.rectangle(annotated, (5, 5), (30, 30), (255, 0, 0), 2)
        return annotated


class FakeModel:
    """Stands in for a YOLO model so video tests run without trained weights."""

    def __init__(self):
        self.calls = 0

    def predict(self, frame, conf=0.25, verbose=False):
        """Record the call and return one fake result."""
        self.calls += 1
        return [FakeResult(frame)]


@pytest.fixture
def fake_model():
    """A fake YOLO model."""
    return FakeModel()


@pytest.fixture
def tiny_video(tmp_path) -> Path:
    """Write a 12-frame, 64x48 .mp4 test video and return its path."""
    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(12):
        frame = np.full((48, 64, 3), i * 20 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def make_image(path: Path) -> None:
    """Write a small solid-color JPEG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((16, 16, 3), dtype=np.uint8))


@pytest.fixture
def fake_roboflow(tmp_path) -> Path:
    """Build a small dataset laid out like the Roboflow export.

    * 8 warehouse-video frames and 4 YouTube frames, spread across all splits
    * one Dalek photo per split, plus one background image (no label file)
    """
    root = tmp_path / "dataset"
    splits = ["train", "valid", "test"]
    for n in range(8):
        split = splits[n % 3]
        stem = f"video_mp4-{n:04d}_jpg.rf.abc{n}"
        make_image(root / split / "images" / f"{stem}.jpg")
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "labels" / f"{stem}.txt").write_text("4 0.5 0.5 0.1 0.2\n")
    for n in range(4):
        split = splits[n % 3]
        stem = f"youtube-{n}_jpg.rf.def{n}"
        make_image(root / split / "images" / f"{stem}.jpg")
        (root / split / "labels" / f"{stem}.txt").write_text("3 0.5 0.5 0.4 0.4\n")
    for split in splits:
        stem = f"dalek-{split}_jpg.rf.ghi"
        make_image(root / split / "images" / f"{stem}.jpg")
        (root / split / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.3 0.6\n")
    make_image(root / "train" / "images" / "empty_jpg.rf.zzz.jpg")
    return root
