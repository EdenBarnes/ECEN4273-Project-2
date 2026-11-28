# ECEN4273 Project 2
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

Findings:
- Training logs showed the baseline was **not overfitting** (validation loss was still falling at epoch 50), so augmentation was not addressing the real problem.
- Augmentation made lightsaber detection significantly worse. Likely causes: HSV jitter alters the blade's color/glow (its main visual cue), and mosaic shrinks images so thin blades become only a few pixels wide. Removing mixup and training 3x longer did not recover the loss.
- Training the baseline for 150 epochs plateaued around 0.82-0.85 after ~epoch 90, about the same as 50 epochs. Training length is not the bottleneck.
- Conclusion so far: the main limitation is the small amount of lightsaber data. Validation has only 19 lightsaber and 15 Dalek instances, so differences of ~0.03 are within noise.
- `train.py` augmentation settings now use `mixup: 0.0`.

### Next steps
- Try a larger input size (`--imgsz 960`) and a larger model (`yolo11m.pt`) to help with thin lightsaber blades
- Collect and annotate more lightsaber images (posters photographed from varied angles/lighting, CC-licensed cosplay photos), keeping each source within a single split
- Evaluate the final chosen model on the test set with `evaluate.py`
