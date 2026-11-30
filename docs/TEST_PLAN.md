# Test Plan: ECEN 4273 Project 2 (Custom Object Detection)

## 1. Purpose and scope
This plan describes how we test the object detection system: the dataset build pipeline, model training configuration, evaluation metrics, and the video detection program (file mode and real-time mode). It covers automated unit and integration tests run with pytest and Jenkins, plus manual tests for model quality and real-world video.

**In scope:** `build_dataset.py`, `train.py`, `evaluate.py`, `detect_video.py`, `generate_docs.py`, the trained model `weights/coco_frozen.pt`.
**Out of scope:** the internals of Ultralytics YOLO, PyTorch and OpenCV (third-party libraries).

## 2. Test levels

| Level | What it checks | How it runs |
|---|---|---|
| Unit | Individual functions in isolation, with no GPU, dataset or trained weights needed | `pytest -m "not integration"` (Jenkins stage "Unit tests") |
| Integration | Several components working together: command-line programs, the full dataset build, the trained model on video | `pytest -m integration` (Jenkins stage "Integration tests") |
| Model evaluation | Accuracy requirements on the held-out test set | `python evaluate.py` (manual, on a GPU machine) |
| System / acceptance | Real-world video in file mode and live webcam mode | Manual, see section 6 |

Tests that need resources a CI agent may not have (trained weights, the rebuilt dataset, Ultralytics) are **skipped automatically** with a reason, rather than failing.

## 3. Environment
- Python 3.12+ with the packages in `requirements-dev.txt` (Ultralytics, PyTorch, OpenCV, pytest)
- Development machine: Windows, RTX 4090 Laptop GPU (training, evaluation, live mode)
- CI: Jenkins agent labeled `python`, CPU-only PyTorch (see `Jenkinsfile`)

Run all tests locally with:
```
pip install -r requirements-dev.txt
python -m pytest
```

## 4. Unit tests

### `tests/test_build_dataset.py`: dataset pipeline
| Test | Expected result |
|---|---|
| `test_source_of_recognizes_single_video_frames` | Frames from the warehouse video and YouTube dog video are identified by name; other images are not |
| `test_coco_boxes_are_converted_to_yolo_format` | A COCO pixel box `[x, y, w, h]` becomes a normalized YOLO line `class xc yc w h` |
| `test_coco_categories_map_to_project_classes` | COCO person/cat/dog map to project classes 4/2/3 |
| `test_other_coco_categories_are_ignored` | Non-project COCO classes (e.g. car) produce no labels |
| `test_images_with_crowd_annotations_are_skipped` | Images with crowd regions are excluded, so no unlabeled people are present |
| `test_tiny_boxes_are_dropped` | Boxes under 2 px are discarded |
| `test_person_only_images_are_capped_but_animals_are_kept` | Person-only images are limited by `--max-person-images`; all cat/dog images are kept |
| `test_video_frames_go_to_train_only` | **Leakage check:** no single-video frames end up in valid or test |
| `test_frame_step_subsamples_video_frames` | `--frame-step N` keeps every Nth frame |
| `test_photos_keep_their_split_and_backgrounds_get_empty_labels` | Independent photos keep their original split; images with no objects get an empty label file |
| `test_write_yaml_lists_all_classes_in_order` | The generated dataset config lists the 5 classes in the correct order |
| `test_download_skips_files_that_already_exist` | Re-running the script does not re-download finished files |
| `test_class_counts` | Box counts per class and split are correct |

### `tests/test_train.py`: training configuration
| Test | Expected result |
|---|---|
| `test_baseline_has_only_horizontal_flip` | Baseline runs disable color jitter, rotation, mosaic and mixup |
| `test_augmented_enables_color_rotation_and_mosaic` | `--augment` enables the improvement-experiment augmentations |
| `test_mixup_is_disabled_in_both_modes` | Mixup stays off (it hurt lightsaber detection) |
| `test_both_modes_set_the_same_keys` | Both modes set the same parameters, so runs are comparable |
| `test_parse_args_defaults_to_full_fine_tuning` | Defaults: `yolo11s.pt`, no freezing, no augmentation, 50 epochs |
| `test_parse_args_frozen_backbone_run` | The command used for the final model parses correctly |
| `test_train_model_rejects_missing_dataset_config` | A missing dataset YAML raises `FileNotFoundError` before training starts |

### `tests/test_evaluate.py`: metrics
| Test | Expected result |
|---|---|
| `test_f1_matches_harmonic_mean` | F1 = 2PR / (P + R) |
| `test_f1_is_one_for_perfect_precision_and_recall` | F1 = 1 when P = R = 1 |
| `test_f1_is_zero_when_precision_and_recall_are_zero` | No division-by-zero error; F1 = 0 |
| `test_per_class_metrics_rows_are_in_class_order` | Per-class rows match the right class names and values |
| `test_format_report_lists_overall_and_every_class` | The report shows overall mAP@0.5 and one line per class |
| `test_parse_args_defaults_to_best_model_and_test_split` | Defaults evaluate the final model on the test split |
| `test_parse_args_rejects_unknown_split` | Invalid split names are rejected |

### `tests/test_detect_video.py`: video program
These tests use a fake model and a generated 12-frame video, so they need no weights or GPU.

| Test | Expected result |
|---|---|
| `test_smooth_fps_first_frame_uses_raw_value` | First FPS value equals 1 / frame time |
| `test_smooth_fps_moves_slowly_toward_new_value` | FPS is smoothed (90% previous, 10% current) |
| `test_smooth_fps_handles_zero_frame_time` | No division-by-zero error |
| `test_draw_fps_changes_the_frame` | The FPS counter is drawn on the frame |
| `test_parse_args_requires_source_or_live` | Running without `--source` or `--live` shows an error |
| `test_parse_args_file_mode` / `test_parse_args_live_mode` | Both modes parse correctly; the default model is `coco_frozen.pt` |
| `test_process_video_writes_every_frame` | The output .mp4 has the same frame count and size as the input; the model runs once per frame |
| `test_process_video_rejects_missing_input` | A missing input file raises a clear error |

## 5. Integration tests (`tests/test_integration.py`)
| Test | Expected result | Needs |
|---|---|---|
| `test_command_line_help_works` (4 scripts) | Each program starts and prints usage | Nothing extra |
| `test_build_dataset_end_to_end_without_leakage` | Running `build_dataset.py` on a sample Roboflow-style dataset produces a valid config, every image has a label file, and no video frames are in valid/test | Nothing extra |
| `test_rebuilt_dataset_has_no_leakage_across_splits` | The real `dataset_v2/` has no single-video frames in valid/test and no image in more than one split | `dataset_v2/` |
| `test_video_detection_with_trained_model` | The trained model annotates every frame of a video end to end | `weights/coco_frozen.pt`, Ultralytics |
| `test_trained_model_has_project_classes` | The trained model's classes are exactly dalek, lightsaber, cat, dog, person | `weights/coco_frozen.pt`, Ultralytics |

### Results
**Nov 28, 2026, development machine (Windows, Python 3.14, RTX 4090 Laptop GPU):** all 44 tests passed (37 unit, 7 integration), including the trained-model and dataset leakage tests.

## 6. Manual tests

### 6.1 Model evaluation (requirement: mAP@0.5 >= 0.70)
`python evaluate.py --weights weights/coco_frozen.pt --data data_v2.yaml`
Pass if overall mAP@0.5 >= 0.70 and per-class precision, recall, F1 and AP are reported.
**Result (Nov 28, 2026):** 0.729, pass. See README for per-class results.

### 6.2 File mode on real-world video
`python detect_video.py --source <clip>.mp4 --output <clip>_out.mp4`
Pass if the output .mp4 plays, has the same length as the input, and shows labeled boxes on visible objects.

| Clip | Expected | Result with `coco_frozen.pt` |
|---|---|---|
| Two people on a street at night | Both people boxed as person | Pass |
| Dog in a red jersey, indoors | Dog boxed as dog | Partial: labeled person in one frame, missed in a blurry frame; a pampas-grass vase labeled cat |
| Upright kitten on a green screen | Kitten boxed as cat | Fail: labeled dog (known limitation, unusual pose and background) |

### 6.3 Real-time mode (A option)
`python detect_video.py --live`
Pass if a window shows the webcam feed with boxes and an FPS counter at or above the camera frame rate (~30 FPS), and `q` closes it.
**Result:** Pass (webcam tested; inference runs at about 50-70 FPS on the RTX 4090 Laptop GPU).

## 7. Pass/fail criteria for a release
- All unit tests pass.
- All integration tests pass or are skipped only for missing resources.
- Test-set mAP@0.5 >= 0.70 with the release model.
- File mode and live mode both run on real video without errors.

## 8. Known risks
- Lightsaber recall is low (0.36 on the test set); more lightsaber training images are needed.
- The test set has only 5 Dalek and 11 lightsaber instances, so per-class scores for those classes are high-variance.
- Unusual poses and backgrounds (e.g. green screens, animals in clothing) can cause misclassification.
