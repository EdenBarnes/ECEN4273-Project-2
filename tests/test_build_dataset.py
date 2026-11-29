"""Unit tests for build_dataset.py (COCO conversion and leakage-free splits)."""

import pytest

import build_dataset as bd


def coco(images, annotations):
    """Build a minimal COCO annotation dict."""
    return {"images": images, "annotations": annotations}


def img(i, name, w=100, h=100):
    return {"id": i, "file_name": name, "width": w, "height": h}


def ann(image_id, category, bbox, crowd=0):
    return {"image_id": image_id, "category_id": category, "bbox": bbox, "iscrowd": crowd}


def test_source_of_recognizes_single_video_frames():
    assert bd.source_of("video_mp4-0001_jpg.rf.x.jpg") == "video_mp4"
    assert bd.source_of("youtube-12_jpg.rf.x.jpg") == "youtube"
    assert bd.source_of("dalek_photo.jpg") is None


def test_coco_boxes_are_converted_to_yolo_format():
    data = coco([img(1, "a.jpg", 100, 200)], [ann(1, 1, [10, 20, 30, 40])])
    labels = bd.coco_yolo_labels(data, max_person_images=10)
    assert labels == {"a.jpg": ["4 0.250000 0.200000 0.300000 0.200000"]}


def test_coco_categories_map_to_project_classes():
    data = coco([img(1, "a.jpg")],
                [ann(1, 1, [0, 0, 10, 10]), ann(1, 17, [0, 0, 10, 10]), ann(1, 18, [0, 0, 10, 10])])
    classes = sorted(line[0] for line in bd.coco_yolo_labels(data, 10)["a.jpg"])
    assert classes == ["2", "3", "4"]  # cat, dog, person


def test_other_coco_categories_are_ignored():
    data = coco([img(1, "car.jpg")], [ann(1, 3, [0, 0, 10, 10])])  # 3 = car
    assert bd.coco_yolo_labels(data, 10) == {}


def test_images_with_crowd_annotations_are_skipped():
    data = coco([img(1, "crowd.jpg")],
                [ann(1, 1, [0, 0, 10, 10]), ann(1, 1, [0, 0, 50, 50], crowd=1)])
    assert bd.coco_yolo_labels(data, 10) == {}


def test_tiny_boxes_are_dropped():
    data = coco([img(1, "a.jpg")], [ann(1, 1, [0, 0, 1, 1]), ann(1, 1, [0, 0, 10, 10])])
    assert len(bd.coco_yolo_labels(data, 10)["a.jpg"]) == 1


def test_person_only_images_are_capped_but_animals_are_kept():
    images = [img(i, f"p{i}.jpg") for i in range(5)] + [img(10, "dog.jpg")]
    anns = [ann(i, 1, [0, 0, 10, 10]) for i in range(5)] + [ann(10, 18, [0, 0, 10, 10])]
    labels = bd.coco_yolo_labels(coco(images, anns), max_person_images=2)
    assert "dog.jpg" in labels
    assert len(labels) == 3


def test_video_frames_go_to_train_only(fake_roboflow, tmp_path):
    out = tmp_path / "out"
    for split in bd.SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    bd.rebuild_roboflow_part(fake_roboflow, out, frame_step=1)
    for split in ("valid", "test"):
        names = [p.name for p in (out / split / "images").iterdir()]
        assert not any(bd.source_of(n) for n in names), f"video frame leaked into {split}"
    train_names = [p.name for p in (out / "train" / "images").iterdir()]
    assert sum(n.startswith("video_mp4") for n in train_names) == 8
    assert sum(n.startswith("youtube") for n in train_names) == 4


def test_frame_step_subsamples_video_frames(fake_roboflow, tmp_path):
    out = tmp_path / "out"
    for split in bd.SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    counts = bd.rebuild_roboflow_part(fake_roboflow, out, frame_step=4)
    assert counts[("train", "warehouse video (person)")] == 2  # 8 frames, every 4th
    assert counts[("train", "YouTube video (dog)")] == 1       # 4 frames, every 4th


def test_photos_keep_their_split_and_backgrounds_get_empty_labels(fake_roboflow, tmp_path):
    out = tmp_path / "out"
    for split in bd.SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    bd.rebuild_roboflow_part(fake_roboflow, out, frame_step=1)
    for split in bd.SPLITS:
        assert (out / split / "labels" / f"dalek-{split}_jpg.rf.ghi.txt").exists()
    empty = out / "train" / "labels" / "empty_jpg.rf.zzz.txt"
    assert empty.exists() and empty.read_text() == ""


def test_write_yaml_lists_all_classes_in_order(tmp_path):
    path = tmp_path / "data.yaml"
    bd.write_yaml(tmp_path / "ds", path)
    text = path.read_text()
    assert "val: valid/images" in text
    for i, name in enumerate(bd.CLASS_NAMES):
        assert f"  {i}: {name}" in text


def test_download_skips_files_that_already_exist(tmp_path):
    existing = tmp_path / "file.zip"
    existing.write_bytes(b"data")
    # No network access needed: an existing file is returned immediately.
    assert bd.download("http://invalid.invalid/file.zip", existing) == existing


def test_class_counts(tmp_path):
    for split in bd.SPLITS:
        (tmp_path / split / "labels").mkdir(parents=True)
    (tmp_path / "train" / "labels" / "a.txt").write_text("0 .5 .5 .1 .1\n4 .5 .5 .1 .1\n4 .1 .1 .1 .1\n")
    counts = bd.class_counts(tmp_path)
    assert counts["train"]["person"] == 2
    assert counts["train"]["dalek"] == 1
    assert sum(counts["test"].values()) == 0
