"""Unit tests for train.py (augmentation settings and command line)."""

import pytest

import train


def test_baseline_has_only_horizontal_flip():
    settings = train.augmentation_settings(False)
    assert settings["fliplr"] == 0.5
    for key in ("hsv_h", "hsv_s", "hsv_v", "degrees", "mosaic", "mixup"):
        assert settings[key] == 0.0


def test_augmented_enables_color_rotation_and_mosaic():
    settings = train.augmentation_settings(True)
    assert settings["hsv_s"] > 0
    assert settings["degrees"] > 0
    assert settings["mosaic"] == 1.0


def test_mixup_is_disabled_in_both_modes():
    # Mixup was removed after it hurt lightsaber detection (see README).
    assert train.augmentation_settings(True)["mixup"] == 0.0
    assert train.augmentation_settings(False)["mixup"] == 0.0


def test_both_modes_set_the_same_keys():
    assert train.augmentation_settings(True).keys() == train.augmentation_settings(False).keys()


def test_parse_args_defaults_to_full_fine_tuning():
    args = train.parse_args([])
    assert args.weights == "yolo11s.pt"
    assert args.freeze == 0
    assert args.augment is False
    assert args.epochs == 50


def test_parse_args_frozen_backbone_run():
    args = train.parse_args(["--data", "data_v2.yaml", "--freeze", "10",
                             "--name", "coco_frozen", "--export-weights", "weights/x.pt"])
    assert args.data == "data_v2.yaml"
    assert args.freeze == 10
    assert args.name == "coco_frozen"
    assert args.export_weights == "weights/x.pt"


def test_train_model_rejects_missing_dataset_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        train.train_model("yolo11s.pt", str(tmp_path / "missing.yaml"))
