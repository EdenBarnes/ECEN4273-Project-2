"""Evaluate a trained YOLO model and report the metrics required by the project:
overall mAP@0.5 and per-class precision, recall, F1 score and AP@0.5."""

import argparse


def f1_score(precision: float, recall: float) -> float:
    """Return the F1 score (harmonic mean of precision and recall).

    Args:
        precision: Precision in the range [0, 1].
        recall: Recall in the range [0, 1].

    Returns:
        The F1 score, or 0.0 when both precision and recall are 0.
    """
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def per_class_metrics(names: dict, precision, recall, ap50) -> list[dict]:
    """Combine per-class metric arrays into one row per class.

    Args:
        names: Mapping of class index -> class name (``model.names``).
        precision: Per-class precision values, indexed by class.
        recall: Per-class recall values, indexed by class.
        ap50: Per-class AP@0.5 values, indexed by class.

    Returns:
        A list of dicts with keys ``name``, ``precision``, ``recall``, ``f1``
        and ``ap50``, in class-index order.
    """
    rows = []
    for i, name in sorted(names.items()):
        p, r = float(precision[i]), float(recall[i])
        rows.append({"name": name, "precision": p, "recall": r,
                     "f1": f1_score(p, r), "ap50": float(ap50[i])})
    return rows


def format_report(map50: float, rows: list[dict]) -> str:
    """Format the evaluation results as printable text."""
    lines = [f"Overall mAP@0.5: {map50:.4f}"]
    for row in rows:
        lines.append(f"{row['name']:12s} | P: {row['precision']:.3f} | "
                     f"R: {row['recall']:.3f} | F1: {row['f1']:.3f} | "
                     f"AP@0.5: {row['ap50']:.3f}")
    return "\n".join(lines)


def evaluate_model(weights_path: str, data_yaml: str, split: str = "test") -> list[dict]:
    """Evaluate a model on one dataset split and print per-class metrics.

    Args:
        weights_path: Trained weights file (.pt).
        data_yaml: Dataset config file (e.g. ``data_v2.yaml``).
        split: Dataset split to evaluate: ``train``, ``val`` or ``test``.

    Returns:
        The per-class metric rows (see ``per_class_metrics``).
    """
    from ultralytics import YOLO  # imported here so the CLI and tests load fast

    model = YOLO(weights_path)
    metrics = model.val(data=data_yaml, split=split)
    rows = per_class_metrics(model.names, metrics.box.p, metrics.box.r, metrics.box.ap50)
    print(format_report(metrics.box.map50, rows))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model.")
    parser.add_argument("--weights", default="weights/coco_frozen.pt",
                        help="Trained weights file (default: weights/coco_frozen.pt).")
    parser.add_argument("--data", default="data_v2.yaml",
                        help="Dataset config (default: data_v2.yaml).")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"],
                        help="Dataset split to evaluate (default: test).")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args.weights, args.data, args.split)
