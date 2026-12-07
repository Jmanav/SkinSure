"""Tests for src/training/run_results.py: per-image test evaluation + results JSON schema."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.training.run_results import evaluate_on_csv, write_results_json
from src.training.train_utils import EXPECTED_CLASSES

CLASSES = sorted(EXPECTED_CLASSES)

SCHEMA_KEYS = {
    "run", "backbone", "seed", "test_set", "n_test", "classes", "test_acc",
    "melanoma_sensitivity", "bcc_sensitivity", "composite", "per_class_sensitivity",
    "per_class_specificity", "confusion_matrix", "predictions", "config",
    "elapsed_seconds", "torch_version", "flwr_version", "device",
}


class ConstantModel(nn.Module):
    """Always predicts class index ``k``."""

    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = k
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        logits = torch.zeros(x.shape[0], len(CLASSES))
        logits[:, self.k] = 1.0
        return logits


@pytest.fixture
def test_csv(tmp_path):
    """Two images per class; the same file name appears under two classes."""
    data_dir = tmp_path / "data"
    rows = []
    for cls in CLASSES:
        for split in ("train", "val"):
            d = data_dir / split / cls
            d.mkdir(parents=True)
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(d / "img0.png")
            rows.append({"path": f"{split}\\{cls}\\img0.png", "label": cls})
    csv_path = tmp_path / "test.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label"])
        w.writeheader()
        w.writerows(rows)
    return data_dir, csv_path, rows


def test_evaluate_on_csv_scores_every_row_in_order(test_csv):
    data_dir, csv_path, rows = test_csv
    mel = CLASSES.index("Melanoma")
    ev = evaluate_on_csv(ConstantModel(mel), data_dir, csv_path, CLASSES,
                         torch.device("cpu"), img_size=8, batch_size=3)
    assert ev["n_test"] == len(rows) == 10
    assert [p["path"] for p in ev["predictions"]] == [r["path"] for r in rows]
    assert all(p["pred"] == "Melanoma" for p in ev["predictions"])
    assert sum(p["correct"] for p in ev["predictions"]) == 2
    cm = np.array(ev["confusion_matrix"])
    assert cm.sum() == 10 and (cm[:, mel] == 2).all()
    m = ev["metrics"]
    assert m["val_acc"] == pytest.approx(0.2)
    assert m["melanoma_sensitivity"] == 1.0 and m["bcc_sensitivity"] == 0.0


def test_missing_test_image_raises(test_csv):
    data_dir, csv_path, rows = test_csv
    (data_dir / "train" / CLASSES[0] / "img0.png").unlink()
    with pytest.raises(FileNotFoundError):
        evaluate_on_csv(ConstantModel(0), data_dir, csv_path, CLASSES, torch.device("cpu"), img_size=8)


def test_results_json_schema(test_csv, tmp_path):
    data_dir, csv_path, _ = test_csv
    ev = evaluate_on_csv(ConstantModel(0), data_dir, csv_path, CLASSES,
                         torch.device("cpu"), img_size=8)
    out = write_results_json(
        tmp_path / "out", run="federated", backbone="efficientnet", seed=7,
        test_set=csv_path, classes=CLASSES, evaluation=ev,
        config={"output": tmp_path, "num_rounds": 2}, started_at=0.0, device="cpu",
    )
    assert out.name == "results_federated_efficientnet_seed7.json"
    payload = json.loads(out.read_text())
    assert set(payload) == SCHEMA_KEYS
    assert payload["seed"] == 7 and payload["n_test"] == 10
    assert payload["classes"] == CLASSES
    assert set(payload["predictions"][0]) == {"path", "label", "pred", "correct"}
    assert len(payload["confusion_matrix"]) == len(CLASSES)
    assert 0.0 <= payload["test_acc"] <= 1.0
    assert payload["config"]["output"] == str(tmp_path)

    with pytest.raises(ValueError):
        write_results_json(tmp_path, run="central", backbone="x", seed=1, test_set=csv_path,
                           classes=CLASSES, evaluation=ev, config={}, started_at=0.0, device="cpu")
