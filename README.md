# ECEN4273 Project 2

Custom object detection with YOLO11. The program detects **Daleks, lightsabers, cats, dogs and people** in video, either from an .mp4 file (writing an annotated .mp4) or from a live camera stream in real time.

## Dependencies
- Python 3.12 or newer (developed on 3.14, 64-bit)
- [Ultralytics](https://docs.ultralytics.com) 8.3+ (installs PyTorch, torchvision, OpenCV, NumPy and PyYAML)
- pytest (for the tests only)

All packages are listed in `requirements.txt` (runtime) and `requirements-dev.txt` (runtime + tests).

## Installation
```bash
git clone https://github.com/EdenBarnes/ECEN4273-Project-2.git
cd ECEN4273-Project-2
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
```

**With an NVIDIA GPU (recommended for training):** install CUDA PyTorch first. Without this step, pip installs the CPU-only version.
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then install the project requirements:
```bash
pip install -r requirements-dev.txt
```

Check the GPU is visible (optional): `python -c "import torch; print(torch.cuda.is_available())"`

The trained model (`weights/coco_frozen.pt`) is included in the repository, so detection works right after installation. No training is needed.

## Usage

### Detect objects in a video file
```bash
python detect_video.py --source input.mp4 --output output.mp4
```
Writes `output.mp4` with a labeled bounding box around each detected object and an FPS counter.

### Real-time detection from a webcam
```bash
python detect_video.py --live
```
Opens a window with the annotated camera feed. Press `q` to quit. Use `--camera 1` to choose a different camera.

Options for both modes: `--weights <file.pt>` (default `weights/coco_frozen.pt`), `--conf <0-1>` minimum confidence (default 0.25).

### Rebuild the dataset
```bash
python build_dataset.py
```
Builds `dataset_v2/` and `data_v2.yaml` from our Roboflow export (`dataset/`, unzipped from `ecen-4237-project-two-group03.v2i.yolov8.zip`) plus person/cat/dog images downloaded from COCO 2017. Single-video sources are kept in the training split only, to avoid leakage. Downloads are resumable; run `python build_dataset.py --help` for options.

### Train a model
```bash
python train.py --data data_v2.yaml --freeze 10 --epochs 50 --batch 32 --device 0 --name coco_frozen --export-weights weights/coco_frozen.pt
```
`--freeze 0` gives full fine-tuning; `--freeze 10` freezes the backbone (the final model). `--augment` enables the stronger augmentation used in the improvement experiments. Run `python train.py --help` for all options.

### Evaluate a model
```bash
python evaluate.py --weights weights/coco_frozen.pt --data data_v2.yaml --split test
```
Prints overall mAP@0.5 and per-class precision, recall, F1 and AP@0.5.

## Testing
```bash
python -m pytest                        # all tests
python -m pytest -m "not integration"   # unit tests only
python -m pytest -m integration         # integration tests only
```
Tests that need the trained weights or the rebuilt dataset are skipped automatically if those are missing. The Jenkins pipeline (`Jenkinsfile`) installs dependencies, runs the unit tests, runs the integration tests and generates the documentation. See [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) for the full test plan.

## Documentation
```bash
python generate_docs.py
```
Generates pydoc HTML pages for every module in `docs/api/` (open `docs/api/index.html`).

## Project structure
| Path | Purpose |
|---|---|
| `detect_video.py` | Video detection program (file mode and real-time mode) |
| `train.py` | Model training |
| `evaluate.py` | Test-set evaluation and metrics |
| `build_dataset.py` | Builds the leakage-free dataset |
| `generate_docs.py` | Generates the pydoc documentation |
| `weights/` | Trained models (`coco_frozen.pt` is the final model) |
| `tests/` | Unit and integration tests |
| `docs/` | Test plan and generated API documentation |
| `Jenkinsfile` | CI pipeline |

## Training Experiments (Nov 28, 2026)

### Setup
- Environment: Python 3.14 (64-bit), PyTorch 2.11.0 + CUDA 12.8 (`--index-url https://download.pytorch.org/whl/cu128`), Ultralytics 8.4
- Hardware: NVIDIA GeForce RTX 4090 Laptop GPU (16 GB)
- Dataset: Roboflow export v2 (`ecen-4237-project-two-group03.v2i.yolov8.zip`) unzipped to `dataset/`
  - 1,076 train / 284 validation / 135 test images
- Changes made to get training working:
  - `data.yaml` paths fixed to match the Roboflow folder layout (`train/images`, `valid/images`, `test/images`) and class 0 named `dalek`
  - `evaluate` renamed to `evaluate.py` and given a command-line entry point (`python evaluate.py --weights <file>.pt`)
  - `.gitignore` now excludes `dataset/`, `runs/`, `.venv/` and downloaded base models (trained weights in `weights/` are kept)

### Approach comparison (YOLO11s, 50 epochs, 640 px, batch 32)
Validation set mAP@0.5:

| Class | A: Full fine-tuning | B: Frozen backbone (`--freeze 10`) |
|---|---|---|
| **All** | **0.839** | 0.832 |
| Dalek | 0.922 | 0.918 |
| Lightsaber | 0.626 | 0.664 |
| Cat | 0.907 | 0.964 |
| Dog | 0.748 | 0.623 |
| Person | 0.989 | 0.990 |
| Precision / Recall | 0.886 / 0.785 | 0.823 / 0.835 |
| Training time | 12.0 min | 8.5 min |

- A trains all weights; B freezes the first 10 layers (backbone) and trains only the later layers.
- Overall performance is comparable. B is ~30% faster and has higher recall but lower precision.
- A was chosen as the base for further experiments (higher mAP@0.5 and precision).
- **Weakness identified:** lightsaber is the weakest class in both approaches (low recall, ~0.53 for A). It has the fewest training examples after Dalek (41 images / 103 boxes) and is a thin object that is hard to detect at 640 px.

### Improvement attempts (all based on approach A)

| Run | Change | mAP@0.5 | Lightsaber AP@0.5 |
|---|---|---|---|
| `full_ft` (baseline) | — | 0.839 | 0.626 |
| `full_ft_aug` | `--augment` (HSV jitter, rotation, mosaic, mixup), 50 epochs | 0.806 | 0.454 |
| `full_ft_aug150` | `--augment` with mixup removed, 150 epochs | 0.775 | 0.451 |
| `full_ft150` | No augmentation, 150 epochs | 0.852 at best epoch (100); 0.812 at epoch 150 | — |
| `s_960` | Input size 960 px (vs. 640), 100 epochs, batch 16 | 0.780 | 0.519 |

Findings:
- Training logs showed the baseline was **not overfitting** (validation loss was still falling at epoch 50), so augmentation was not addressing the real problem.
- Augmentation made lightsaber detection significantly worse. Likely causes: HSV jitter alters the blade's color/glow (its main visual cue), and mosaic shrinks images so thin blades become only a few pixels wide. Removing mixup and training 3x longer did not recover the loss.
- Training the baseline for 150 epochs plateaued around 0.82-0.85 after ~epoch 90, about the same as 50 epochs. Training length is not the bottleneck.
- Conclusion so far: the main limitation is the small amount of lightsaber data. Validation has only 19 lightsaber and 15 Dalek instances, so differences of ~0.03 are within noise.
- Increasing input size to 960 px did not help (0.780; best epoch 0.792) and doubled inference time (7.1 ms vs 3.6 ms per image). Lightsaber recall stayed low (0.42).
- `train.py` augmentation settings now use `mixup: 0.0`.

### Test set results on the original dataset (`weights/full_ft.pt`)
> **Superseded:** these numbers are inflated by data leakage. See "Video testing and dataset problems" below.

Full fine-tuning, YOLO11s, 50 epochs, 640 px. Evaluated once on the held-out test set (135 images, 702 objects) with `python evaluate.py --weights weights/full_ft.pt`.

| Class | Precision | Recall | F1 | AP@0.5 |
|---|---|---|---|---|
| Dalek | 0.893 | 1.000 | 0.944 | 1.000 |
| Lightsaber | 0.415 | 0.364 | 0.387 | 0.331 |
| Cat | 0.759 | 0.710 | 0.734 | 0.779 |
| Dog | 0.700 | 0.833 | 0.761 | 0.789 |
| Person | 0.984 | 0.992 | 0.988 | 0.990 |
| **Overall mAP@0.5** | | | | **0.778** |

- Meets the 0.70 mAP@0.5 requirement on our test set.
- Lightsaber remains the weakest class (AP 0.331), consistent with validation results.
- The test set contains only 5 Dalek and 11 lightsaber instances, so per-class results for those classes are high-variance.
- Note: some Dalek, lightsaber and cat annotations are polygons rather than boxes; Ultralytics converts them to bounding boxes automatically.

## Video testing and dataset problems (Nov 28, 2026)

### Video detection program
`detect_video.py` now has a command-line interface and an on-screen FPS counter:
- File mode (required): `python detect_video.py --source input.mp4 --output output.mp4`
- Real-time mode (A option): `python detect_video.py --live` (webcam, press `q` to quit; `--camera N` to pick a camera)
- `--weights` selects the model (default `weights/coco_frozen.pt`), `--conf` sets the confidence threshold (default 0.25)

Real-time webcam mode was tested successfully. File mode runs at roughly 50-70 FPS on the RTX 4090 Laptop GPU.

### Real-world video results with `full_ft.pt`
| Clip | Content | Result |
|---|---|---|
| `cat_test.mp4` | Kitten standing upright, green-screen background | Labeled **dog** (0.69-0.75 confidence) on every frame |
| `people_test1.mp4` | Crowd at night, handheld | **No detections** |
| `people_test2.mp4` | Two people on a street at night, clearly visible | **No detections** |
| `dog_test.mp4` | Black dog in a red coat, indoors | **No detections** |

The model scored 0.99 AP on person in the test set but failed to detect any real people, so the dataset was investigated.

### Problems found in the original dataset
Labels were traced back to their source images:

| Class | Source of labels |
|---|---|
| Person | **All 6,302 boxes** come from a single overhead warehouse video (small figures seen from above) |
| Dog | 348 of 379 boxes come from **one YouTube video** |
| Cat, Dalek, lightsaber | Separate images from many sources |

1. **Single-source bias:** the model learned "person = small figure on a warehouse floor" and "dog = the dog in one video", not people and dogs in general.
2. **Data leakage:** frames of both videos were split across train, validation and test, so the test set contained near-duplicates of training frames. This violates the assignment's rule against splitting a video sequence across sets and explains the inflated person (0.99) and overall (0.778) test scores.
3. Images had been stretched to 512x512 by Roboflow preprocessing, and some annotations were polygons rather than boxes (converted to boxes by Ultralytics).

Confirmation: the original pretrained `yolo11s.pt` (trained on COCO) detected the people in `people_test2.mp4`, while our fine-tuned model did not.

### Rebuilt dataset (`build_dataset.py` -> `dataset_v2/`, `data_v2.yaml`)
- All frames of the warehouse video and the YouTube dog video moved to **train only**, sub-sampled to every 4th frame (200 and 89 frames) because consecutive frames are near-duplicates.
- Dalek, lightsaber, cat and dog photos keep their original splits.
- Added real-world person, cat and dog images from **COCO 2017 val** (all cat/dog images plus up to 800 person-only images, crowd annotations excluded), converted to our class numbers and split 70/15/15. COCO val2017 is not part of the data YOLO11 was pretrained on.
- Usage: `python build_dataset.py` (downloads are resumable), then train with `--data data_v2.yaml`.

### Results on the rebuilt dataset (validation set)
| Run | Settings | mAP@0.5 | Dalek | Lightsaber | Cat | Dog | Person |
|---|---|---|---|---|---|---|---|
| `coco_mix` | Full fine-tuning, 50 epochs | 0.695 | 0.861 | 0.644 | 0.824 | 0.524 | 0.621 |
| `coco_frozen` | Frozen backbone (`--freeze 10`), 50 epochs | **0.763** | 0.880 | 0.584 | 0.925 | 0.661 | 0.767 |

- The lower score reflects a harder, leak-free validation set (real-world COCO images instead of frames from training videos).
- Training was still improving at epoch 50 (mAP 0.17 at epoch 5, 0.63 at 40, 0.68 at 50; validation loss still falling).
- Full fine-tuning overwrote the pretrained COCO features early in training (mAP 0.17 at epoch 5), so the model spent most of the run relearning person/cat/dog.
- Person and dog have low recall (0.50 and 0.36).
- Freezing the backbone (`--freeze 10`) keeps the pretrained COCO features and only trains the later layers. It improved overall mAP@0.5 from 0.695 to 0.763, with the biggest gains on person (0.621 -> 0.767), cat (0.824 -> 0.925) and dog (0.524 -> 0.661).
- The frozen model scored 0.624 after just one epoch (vs 0.17 at epoch 5 for full fine-tuning), confirming that it keeps the pretrained knowledge. It peaked at 0.794 around epoch 21 and plateaued at ~0.73-0.77 after epoch 30 (validation loss flat), so longer training is unlikely to help.
- On the leak-free dataset, approach B (frozen backbone) clearly beats approach A, the opposite of the result on the original leaky dataset, where the two were tied.
- Lightsaber is still the weakest class (0.584).

### Real-world video results with `coco_frozen.pt`
| Clip | Original model (`full_ft.pt`) | Rebuilt dataset, frozen backbone (`coco_frozen.pt`) |
|---|---|---|
| `people_test2.mp4` | No detections | Both people detected on every sampled frame (0.78-0.89 confidence), plus partially visible bystanders at the frame edges |
| `dog_test.mp4` | No detections | Inconsistent: the dog (wearing a red jersey) was labeled **person** (0.91) in one frame and missed in a blurry frame; a vase of dried pampas grass was labeled **cat** (0.81) |
| `cat_test.mp4` | Labeled dog (0.69-0.75) | Still labeled **dog**, now with higher confidence (0.88-0.91) |

- Person detection on real video went from completely failing to working well, which confirms the dataset fix.
- Remaining errors are on unusual inputs: a dog wearing human clothing (jersey) is read as a person, fluffy textures are mistaken for fur, and an upright kitten on a green screen is read as a dog. These poses and contexts are rare in the training data.

### Final test set results (`weights/coco_frozen.pt`, rebuilt dataset)
Evaluated once on the leak-free test set with `python evaluate.py --weights weights/coco_frozen.pt --data data_v2.yaml`.

| Class | Precision | Recall | F1 | AP@0.5 |
|---|---|---|---|---|
| Dalek | 0.971 | 1.000 | 0.985 | 1.000 |
| Lightsaber | 0.756 | 0.364 | 0.491 | 0.334 |
| Cat | 0.897 | 0.778 | 0.833 | 0.850 |
| Dog | 0.765 | 0.570 | 0.654 | 0.713 |
| Person | 0.866 | 0.572 | 0.689 | 0.746 |
| **Overall mAP@0.5** | | | | **0.729** |

- Meets the 0.70 mAP@0.5 requirement on a test set with no leakage.
- Lightsaber is the weakest class: predictions are mostly correct (precision 0.756) but most lightsabers are missed (recall 0.364).
- The test set has only 5 Dalek and 11 lightsaber instances, so those two per-class scores are high-variance.

## Testing, CI and documentation (Nov 28, 2026)
- Added `requirements.txt` and `requirements-dev.txt`.
- Refactored the scripts so their logic is testable: Ultralytics is imported only when a model is loaded, and small helper functions were split out (`augmentation_settings`, `f1_score`, `per_class_metrics`, `smooth_fps`, `draw_fps`). Behavior is unchanged, except that the FPS counter now has a black outline so it is readable on any background.
- Added 44 pytest tests in `tests/` (37 unit, 7 integration), described in `docs/TEST_PLAN.md`. Unit tests use a fake model and generated video, so they need no GPU, dataset or weights.
- Filled in the `Jenkinsfile`: setup (CPU PyTorch + requirements), unit tests, integration tests, and documentation stages, with JUnit test reports.
- Added `generate_docs.py`, which writes pydoc HTML for every module to `docs/api/`.

### Next steps
- Collect and annotate more lightsaber images (posters photographed from varied angles/lighting, CC-licensed cosplay photos), keeping each source within a single split, then rebuild the dataset and retrain
- Write up the approach comparison and improvement sections for the final report from the results above
