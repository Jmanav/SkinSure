"""Per-image evaluation on a test CSV and machine-readable per-run results.

Shared by ``scripts/train_baseline.py`` (run="centralized") and
``scripts/run_fl_simulation.py`` (run="federated") so both runs are scored by
exactly the same code on exactly the same images, and their per-image
predictions can be paired (e.g. McNemar) via the test CSV's ``path`` column.

The images are read straight from ``data_dir / <path>``; nothing is copied, so
two CSV rows can never collide on file name and the evaluated set is exactly
the CSV (a missing file is an error, not a silent skip).
"""
from __future__ import annotations

import csv
import importlib.metadata
import json
import time
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader

from src.training.train_utils import get_val_transform, metrics_from_predictions


def csv_path_parts(path_str: str) -> tuple[str, ...]:
    """Components of a split-CSV ``path`` entry, e.g. ("train", "Melanoma", "x.jpg").

    Split CSVs written on Windows use backslashes; normalise them so the same
    CSV works on Linux (Kaggle) too.
    """
    return PurePosixPath(path_str.replace("\\", "/")).parts


def resolve_csv_path(data_dir: Path, path_str: str) -> Path:
    """Resolve a split-CSV ``path`` entry to a file under ``data_dir``."""
    return Path(data_dir).joinpath(*csv_path_parts(path_str))


def _label_from_row(row: dict[str, str]) -> str:
    label = (row.get("label") or "").strip()
    if label:
        return label
    # Fallback for CSVs without a label column: <split>/<class>/<file>.
    return csv_path_parts(row["path"])[1]


class CsvImageDataset(Dataset):
    """Images listed in a split CSV (columns ``path`` and optionally ``label``).

    ``__getitem__`` returns ``(image_tensor, class_index, row_index)``.
    """

    def __init__(self, data_dir: Path, csv_path: Path, classes: list[str], transform) -> None:
        self.classes = list(classes)
        self.transform = transform
        class_to_idx = {c: i for i, c in enumerate(self.classes)}

        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        self.paths: list[str] = []
        self.files: list[Path] = []
        self.targets: list[int] = []
        missing: list[str] = []
        seen: set[str] = set()
        for row in rows:
            path_str = row["path"]
            if path_str in seen:
                raise ValueError(f"Duplicate path in {csv_path}: {path_str}")
            seen.add(path_str)
            label = _label_from_row(row)
            if label not in class_to_idx:
                raise ValueError(f"Unknown label {label!r} for {path_str} (classes: {self.classes})")
            file = resolve_csv_path(data_dir, path_str)
            if not file.exists():
                missing.append(path_str)
                continue
            self.paths.append(path_str)
            self.files.append(file)
            self.targets.append(class_to_idx[label])

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(rows)} images listed in {csv_path} were not found "
                f"under {data_dir} (first: {missing[:3]}). Refusing to evaluate on a "
                f"partial test set."
            )
        if not self.paths:
            raise ValueError(f"{csv_path} lists no images")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = default_loader(str(self.files[idx]))
        return self.transform(img), self.targets[idx], idx


@torch.no_grad()
def evaluate_on_csv(
    model: nn.Module,
    data_dir: Path,
    test_csv: Path,
    classes: list[str],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 16,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Score ``model`` on every image in ``test_csv``, in CSV order.

    ``classes`` must be the class order the model was trained with (output
    index i means ``classes[i]``). Inference runs in fp32 (no AMP).

    Returns a dict with: ``metrics`` (as ``metrics_from_predictions``),
    ``confusion_matrix`` (rows=true, cols=pred, ``classes`` order),
    ``predictions`` (one dict per CSV row, CSV order) and ``n_test``.
    """
    dataset = CsvImageDataset(data_dir, test_csv, classes, get_val_transform(img_size))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model.eval()
    preds = np.full(len(dataset), -1, dtype=np.int64)
    for imgs, _, idxs in loader:
        logits = model(imgs.to(device))
        preds[idxs.numpy()] = logits.argmax(1).cpu().numpy()
    if (preds < 0).any():
        raise RuntimeError("some test images were not scored")

    labels = np.asarray(dataset.targets, dtype=np.int64)
    n_cls = len(classes)
    confusion = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(confusion, (labels, preds), 1)

    predictions = [
        {
            "path": dataset.paths[i],
            "label": classes[labels[i]],
            "pred": classes[preds[i]],
            "correct": bool(labels[i] == preds[i]),
        }
        for i in range(len(dataset))
    ]
    return {
        "metrics": metrics_from_predictions(preds, labels, classes),
        "confusion_matrix": confusion.tolist(),
        "predictions": predictions,
        "n_test": len(dataset),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _flwr_version() -> str | None:
    try:
        return importlib.metadata.version("flwr")
    except importlib.metadata.PackageNotFoundError:
        return None


def results_filename(run: str, backbone: str, seed: int) -> str:
    return f"results_{run}_{backbone}_seed{seed}.json"


def write_results_json(
    output_dir: Path,
    *,
    run: str,
    backbone: str,
    seed: int,
    test_set: Path | str,
    classes: list[str],
    evaluation: dict[str, Any],
    config: dict[str, Any],
    started_at: float,
    device: torch.device | str,
) -> Path:
    """Write ``<output_dir>/results_<run>_<backbone>_seed<seed>.json``.

    ``evaluation`` is the return value of ``evaluate_on_csv``; ``started_at`` is
    a ``time.time()`` stamp taken at the start of the run. All rates are 0-1
    fractions.
    """
    if run not in ("centralized", "federated"):
        raise ValueError(f"run must be 'centralized' or 'federated', got {run!r}")
    m = evaluation["metrics"]
    payload = {
        "run": run,
        "backbone": backbone,
        "seed": int(seed),
        "test_set": str(test_set),
        "n_test": int(evaluation["n_test"]),
        "classes": list(classes),
        "test_acc": float(m["val_acc"]),
        "melanoma_sensitivity": float(m["melanoma_sensitivity"]),
        "bcc_sensitivity": float(m["bcc_sensitivity"]),
        "composite": float(m["composite"]),
        "per_class_sensitivity": {c: float(m["per_class_sensitivity"][c]) for c in classes},
        "per_class_specificity": {c: float(m["per_class_specificity"][c]) for c in classes},
        "confusion_matrix": [[int(x) for x in row] for row in evaluation["confusion_matrix"]],
        "predictions": evaluation["predictions"],
        "config": _jsonable(config),
        "elapsed_seconds": float(time.time() - started_at),
        "torch_version": torch.__version__,
        "flwr_version": _flwr_version(),
        "device": str(device),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / results_filename(run, backbone, seed)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path
