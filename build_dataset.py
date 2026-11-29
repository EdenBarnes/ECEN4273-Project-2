"""Rebuild the training dataset with leakage-free splits and real-world
person/cat/dog images from COCO.

Why this exists
---------------
The original Roboflow export had two problems:

1. Every ``person`` label came from one overhead warehouse video, and most
   ``dog`` labels came from one YouTube video. The model learned those two
   scenes instead of people and dogs in general.
2. Frames from those videos were split across train/valid/test, so the test
   set contained near-duplicates of training frames (data leakage), which the
   assignment forbids and which inflated the test scores.

What this script does
---------------------
* Copies the original Roboflow dataset into ``dataset_v2/``:
    - all frames of the warehouse video and the YouTube dog video go to
      **train only** (sub-sampled, since consecutive frames are near-duplicates)
    - all other images (Dalek, lightsaber, cat and dog photos) keep their
      original split
* Downloads COCO 2017 validation annotations and the COCO images that contain
  a person, cat or dog, converts their boxes to YOLO format with this
  project's class numbers, and splits them randomly into train/valid/test.
* Writes ``data_v2.yaml`` for training.

Usage::

    python build_dataset.py
    python train.py --data data_v2.yaml --name coco_mix --epochs 50 --batch 32 --device 0

Only the Python standard library is required. Downloads are resumable, so
the script can be re-run safely if the connection drops.
"""

import argparse
import json
import random
import shutil
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Project class numbers (must match data.yaml)
CLASS_NAMES = ["dalek", "lightsaber", "cat", "dog", "person"]

# COCO category id -> project class number
COCO_TO_PROJECT = {1: 4, 17: 2, 18: 3}  # person, cat, dog

COCO_ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{file_name}"

# Filename prefixes of the frames that came from single video sources
VIDEO_SOURCES = {
    "video_mp4": "warehouse video (person)",
    "youtube": "YouTube video (dog)",
}

SPLITS = ("train", "valid", "test")


def download(url: str, dest: Path, retries: int = 10) -> Path:
    """Download ``url`` to ``dest``, resuming a partial file after errors.

    Args:
        url: Address to download.
        dest: Destination file path.
        retries: Number of attempts before giving up.

    Returns:
        The destination path.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        return dest

    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                # Server ignored the Range header: start the file over
                mode = "ab" if have and response.status == 206 else "wb"
                total = response.headers.get("Content-Length")
                total = int(total) + (have if mode == "ab" else 0) if total else None
                done = have if mode == "ab" else 0
                last_print = 0.0
                with open(part, mode) as f:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total and time.time() - last_print > 2:
                            print(f"  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB",
                                  end="\r", flush=True)
                            last_print = time.time()
            part.replace(dest)
            print(f"  {dest.name}: done{' ' * 30}")
            return dest
        except Exception as error:  # network errors: wait and resume
            print(f"\n  Download interrupted ({error}); retry {attempt}/{retries}...")
            time.sleep(min(5 * attempt, 30))
    raise RuntimeError(f"Could not download {url}")


def source_of(image_name: str) -> str | None:
    """Return the video-source prefix of a Roboflow image name, if any."""
    for prefix in VIDEO_SOURCES:
        if image_name.startswith(prefix):
            return prefix
    return None


def copy_pair(image: Path, label_dir: Path, out_split: Path) -> None:
    """Copy an image and its YOLO label file into ``out_split``."""
    label = label_dir / (image.stem + ".txt")
    shutil.copy2(image, out_split / "images" / image.name)
    if label.exists():
        shutil.copy2(label, out_split / "labels" / label.name)
    else:  # background image with no objects
        (out_split / "labels" / label.name).touch()


def rebuild_roboflow_part(src: Path, out: Path, frame_step: int) -> Counter:
    """Copy the Roboflow dataset, moving single-video frames into train.

    Args:
        src: Original dataset folder (with train/valid/test subfolders).
        out: New dataset folder.
        frame_step: Keep every Nth frame from each single-video source.

    Returns:
        Counts of copied images per (split, source) pair.
    """
    counts = Counter()
    video_frames = {prefix: [] for prefix in VIDEO_SOURCES}

    for split in SPLITS:
        for image in sorted((src / split / "images").iterdir()):
            prefix = source_of(image.name)
            if prefix:
                video_frames[prefix].append((image, src / split / "labels"))
            else:
                copy_pair(image, src / split / "labels", out / split)
                counts[(split, "other images")] += 1

    # All frames of each video go to train, sub-sampled in frame order
    for prefix, frames in video_frames.items():
        frames.sort(key=lambda pair: pair[0].name)
        for image, label_dir in frames[::frame_step]:
            copy_pair(image, label_dir, out / "train")
            counts[("train", VIDEO_SOURCES[prefix])] += 1
    return counts


def coco_yolo_labels(annotations: dict, max_person_images: int) -> dict:
    """Select COCO images with a person, cat or dog and build YOLO labels.

    Images containing a crowd annotation of a selected class are skipped,
    because crowd regions are not boxed individually.

    Args:
        annotations: Parsed COCO ``instances_val2017.json``.
        max_person_images: Cap on images whose only selected class is person.

    Returns:
        Mapping of COCO file name -> list of YOLO label lines.
    """
    images = {image["id"]: image for image in annotations["images"]}
    labels: dict[int, list[str]] = {}
    crowded: set[int] = set()

    for ann in annotations["annotations"]:
        project_class = COCO_TO_PROJECT.get(ann["category_id"])
        if project_class is None:
            continue
        if ann.get("iscrowd"):
            crowded.add(ann["image_id"])
            continue
        image = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue
        iw, ih = image["width"], image["height"]
        line = (f"{project_class} {(x + w / 2) / iw:.6f} {(y + h / 2) / ih:.6f} "
                f"{w / iw:.6f} {h / ih:.6f}")
        labels.setdefault(ann["image_id"], []).append(line)

    for image_id in crowded:
        labels.pop(image_id, None)

    # Keep every image with a cat or dog; cap person-only images
    rng = random.Random(0)
    animal = [i for i, lines in labels.items() if any(l[0] in "23" for l in lines)]
    animal_set = set(animal)
    person_only = [i for i in labels if i not in animal_set]
    rng.shuffle(person_only)
    chosen = animal + person_only[:max_person_images]
    return {images[i]["file_name"]: labels[i] for i in chosen}


def add_coco_part(out: Path, cache: Path, max_person_images: int,
                  val_frac: float, test_frac: float, workers: int) -> Counter:
    """Download selected COCO images and add them to the new dataset.

    Returns:
        Counts of added images per (split, "COCO") pair.
    """
    ann_zip = download(COCO_ANNOTATIONS_URL, cache / "annotations_trainval2017.zip")
    with zipfile.ZipFile(ann_zip) as z:
        annotations = json.loads(z.read("annotations/instances_val2017.json"))

    selected = coco_yolo_labels(annotations, max_person_images)
    names = sorted(selected)
    random.Random(42).shuffle(names)
    n_val = int(len(names) * val_frac)
    n_test = int(len(names) * test_frac)
    split_of = {}
    for i, name in enumerate(names):
        split_of[name] = "valid" if i < n_val else "test" if i < n_val + n_test else "train"

    image_cache = cache / "val2017"
    print(f"Downloading {len(names)} COCO images...")
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(download, COCO_IMAGE_URL.format(file_name=n),
                            image_cache / n, 5): n for n in names}
        for k, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except RuntimeError:
                failed.append(jobs[job])
            if k % 100 == 0:
                print(f"  {k}/{len(names)} images")

    counts = Counter()
    for name in names:
        if name in failed:
            continue
        split = out / split_of[name]
        stem = "coco_" + Path(name).stem
        shutil.copy2(image_cache / name, split / "images" / f"{stem}.jpg")
        (split / "labels" / f"{stem}.txt").write_text("\n".join(selected[name]) + "\n")
        counts[(split_of[name], "COCO")] += 1
    if failed:
        print(f"Warning: {len(failed)} COCO images could not be downloaded and were skipped.")
    return counts


def class_counts(out: Path) -> dict:
    """Count boxes per class in each split of the new dataset."""
    result = {}
    for split in SPLITS:
        c = Counter()
        for label in (out / split / "labels").glob("*.txt"):
            for line in label.read_text().splitlines():
                if line.strip():
                    c[CLASS_NAMES[int(line.split()[0])]] += 1
        result[split] = c
    return result


def write_yaml(out: Path, yaml_path: Path) -> None:
    """Write the Ultralytics dataset config for the new dataset."""
    lines = [f"path: {out.as_posix()}", "train: train/images", "val: valid/images",
             "test: test/images", "", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    yaml_path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", default="dataset", help="Original Roboflow dataset folder.")
    p.add_argument("--out", default="dataset_v2", help="Folder for the rebuilt dataset.")
    p.add_argument("--yaml", default="data_v2.yaml", help="Dataset config to write.")
    p.add_argument("--cache", default="coco_cache", help="Folder for COCO downloads.")
    p.add_argument("--frame-step", type=int, default=4,
                   help="Keep every Nth frame of the single-video sources (default: 4).")
    p.add_argument("--max-person-images", type=int, default=800,
                   help="Max COCO images whose only selected class is person (default: 800).")
    p.add_argument("--val-frac", type=float, default=0.15, help="COCO validation fraction.")
    p.add_argument("--test-frac", type=float, default=0.15, help="COCO test fraction.")
    p.add_argument("--workers", type=int, default=16, help="Parallel image downloads.")
    p.add_argument("--skip-coco", action="store_true",
                   help="Only rebuild the Roboflow part (no downloads).")
    return p.parse_args()


def main() -> None:
    """Build the dataset and print a summary."""
    args = parse_args()
    src, out = Path(args.src), Path(args.out)
    if not (src / "train" / "images").is_dir():
        raise SystemExit(f"Original dataset not found at {src}/train/images")
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)

    print("Copying Roboflow images (single-video frames -> train only)...")
    counts = rebuild_roboflow_part(src, out, args.frame_step)
    if not args.skip_coco:
        counts += add_coco_part(out, Path(args.cache), args.max_person_images,
                                args.val_frac, args.test_frac, args.workers)
    write_yaml(out, Path(args.yaml))

    print("\nImages per split and source:")
    for (split, source), n in sorted(counts.items()):
        print(f"  {split:5s} | {source:28s} | {n}")
    print("\nBoxes per class:")
    for split, c in class_counts(out).items():
        print(f"  {split:5s} | " + " | ".join(f"{k} {c.get(k, 0)}" for k in CLASS_NAMES))
    print(f"\nDone. Train with: python train.py --data {args.yaml} --name coco_mix")


if __name__ == "__main__":
    main()
