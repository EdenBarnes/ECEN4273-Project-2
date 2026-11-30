"""Integration tests: run several components together end to end.

Tests that need Ultralytics, the trained weights or the rebuilt dataset are
skipped automatically when those are not available (e.g. on a CI agent
without the dataset).
"""

import subprocess
import sys
from pathlib import Path

import cv2
import pytest

import build_dataset as bd
import detect_video

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "coco_frozen.pt"
DATASET = ROOT / "dataset_v2"

pytestmark = pytest.mark.integration


def run(*args, cwd=ROOT):
    """Run a Python command and return the completed process."""
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)


@pytest.mark.parametrize("script", ["train.py", "evaluate.py", "detect_video.py", "build_dataset.py"])
def test_command_line_help_works(script):
    result = run(script, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


def test_build_dataset_end_to_end_without_leakage(fake_roboflow, tmp_path):
    out, cfg = tmp_path / "dataset_v2", tmp_path / "data_v2.yaml"
    result = run(str(ROOT / "build_dataset.py"), "--src", str(fake_roboflow), "--out", str(out),
                 "--yaml", str(cfg), "--skip-coco", "--frame-step", "1", cwd=tmp_path)
    assert result.returncode == 0, result.stderr

    config = cfg.read_text()
    assert "val: valid/images" in config
    for i, name in enumerate(bd.CLASS_NAMES):
        assert f"  {i}: {name}" in config
    for split in ("valid", "test"):
        assert not any(bd.source_of(p.name) for p in (out / split / "images").iterdir())
    for split in bd.SPLITS:
        images = {p.stem for p in (out / split / "images").iterdir()}
        labels = {p.stem for p in (out / split / "labels").iterdir()}
        assert images == labels, f"every image in {split} needs a label file"


@pytest.mark.skipif(not DATASET.exists(), reason="rebuilt dataset not present")
def test_rebuilt_dataset_has_no_leakage_across_splits():
    stems = {s: {p.stem for p in (DATASET / s / "images").iterdir()} for s in bd.SPLITS}
    for split in ("valid", "test"):
        leaked = [n for n in stems[split] if bd.source_of(n)]
        assert not leaked, f"single-video frames found in {split}: {leaked[:3]}"
    assert not stems["train"] & stems["valid"]
    assert not stems["train"] & stems["test"]
    assert not stems["valid"] & stems["test"]


@pytest.mark.skipif(not WEIGHTS.exists(), reason="trained weights not present")
def test_video_detection_with_trained_model(tiny_video, tmp_path):
    pytest.importorskip("ultralytics")
    output = tmp_path / "annotated.mp4"
    frames = detect_video.process_video(str(WEIGHTS), str(tiny_video), str(output))
    assert frames == 12
    cap = cv2.VideoCapture(str(output))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    cap.release()


@pytest.mark.skipif(not WEIGHTS.exists(), reason="trained weights not present")
def test_trained_model_has_project_classes():
    ultralytics = pytest.importorskip("ultralytics")
    model = ultralytics.YOLO(str(WEIGHTS))
    assert list(model.names.values()) == bd.CLASS_NAMES
