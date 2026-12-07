"""Tests for scripts/make_splits.py and scripts/make_federated_shards.py."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

EXPECTED_CLASSES = ["Basal_Cell_Carcinoma", "Eczema", "Keratosis", "Melanoma", "Tinea"]


@pytest.fixture
def fake_dataset(tmp_path):
    """Create a flat dataset with 50 images per class."""
    for cls in EXPECTED_CLASSES:
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(50):
            img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
            img.save(cls_dir / f"{i}.jpg")
    return tmp_path


@pytest.fixture
def presplit_dataset(tmp_path):
    """Create a pre-split dataset (train/val/test layout)."""
    for split in ["train", "val", "test"]:
        for cls in EXPECTED_CLASSES:
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            n = {"train": 30, "val": 10, "test": 10}[split]
            for i in range(n):
                img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
                img.save(d / f"{i}.jpg")
    return tmp_path


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class TestMakeSplits:
    def test_flat_dataset(self, fake_dataset, tmp_path):
        out_dir = tmp_path / "out"
        result = subprocess.run(
            [sys.executable, "scripts/make_splits.py",
             "--data-dir", str(fake_dataset),
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        assert result.returncode == 0, result.stderr

        pool = read_csv(out_dir / "trainable_pool.csv")
        test = read_csv(out_dir / "global_test.csv")

        assert len(pool) + len(test) == 250
        assert len(test) >= 25

        test_labels = {r["label"] for r in test}
        pool_labels = {r["label"] for r in pool}
        assert test_labels == set(EXPECTED_CLASSES)
        assert pool_labels == set(EXPECTED_CLASSES)

    def test_presplit_dataset(self, presplit_dataset, tmp_path):
        out_dir = tmp_path / "out"
        result = subprocess.run(
            [sys.executable, "scripts/make_splits.py",
             "--data-dir", str(presplit_dataset),
             "--presplit",
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        assert result.returncode == 0, result.stderr

        pool = read_csv(out_dir / "trainable_pool.csv")
        test = read_csv(out_dir / "global_test.csv")
        assert len(pool) + len(test) == 250

    def test_no_overlap(self, fake_dataset, tmp_path):
        out_dir = tmp_path / "out"
        subprocess.run(
            [sys.executable, "scripts/make_splits.py",
             "--data-dir", str(fake_dataset),
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        pool_paths = {r["path"] for r in read_csv(out_dir / "trainable_pool.csv")}
        test_paths = {r["path"] for r in read_csv(out_dir / "global_test.csv")}
        assert pool_paths.isdisjoint(test_paths)


class TestMakeFederatedShards:
    @pytest.fixture
    def pool_csv(self, fake_dataset, tmp_path):
        out_dir = tmp_path / "splits"
        subprocess.run(
            [sys.executable, "scripts/make_splits.py",
             "--data-dir", str(fake_dataset),
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        return out_dir / "trainable_pool.csv"

    def test_iid_shards(self, pool_csv, tmp_path):
        out_dir = tmp_path / "shards"
        result = subprocess.run(
            [sys.executable, "scripts/make_federated_shards.py",
             "--strategy", "iid",
             "--pool", str(pool_csv),
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        assert result.returncode == 0, result.stderr

        total = 0
        for name in ["hospital_a", "hospital_b", "hospital_c"]:
            rows = read_csv(out_dir / f"{name}.csv")
            assert len(rows) > 0
            total += len(rows)

        pool_rows = read_csv(pool_csv)
        assert total == len(pool_rows)

    def test_noniid_shards(self, pool_csv, tmp_path):
        out_dir = tmp_path / "shards"
        result = subprocess.run(
            [sys.executable, "scripts/make_federated_shards.py",
             "--strategy", "noniid",
             "--pool", str(pool_csv),
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        assert result.returncode == 0, result.stderr

        total = 0
        for name in ["hospital_a", "hospital_b", "hospital_c"]:
            rows = read_csv(out_dir / f"{name}.csv")
            assert len(rows) > 0
            total += len(rows)

        pool_rows = read_csv(pool_csv)
        assert total == len(pool_rows)

    def test_no_overlap_between_shards(self, pool_csv, tmp_path):
        out_dir = tmp_path / "shards"
        subprocess.run(
            [sys.executable, "scripts/make_federated_shards.py",
             "--strategy", "noniid",
             "--pool", str(pool_csv),
             "--output-dir", str(out_dir),
             "--seed", "42"],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[2]),
        )
        all_paths: list[str] = []
        for name in ["hospital_a", "hospital_b", "hospital_c"]:
            rows = read_csv(out_dir / f"{name}.csv")
            all_paths.extend(r["path"] for r in rows)
        assert len(all_paths) == len(set(all_paths))


REPO_ROOT = Path(__file__).parents[2]


def run_make_splits(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/make_splits.py", *args],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )


def write_manifest(path: Path, rows: list[tuple[str, str]]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)
    return path


class TestCleanTestManifest:
    """--presplit --clean-test-manifest: fixed test set, pool = train/ + val/."""

    @pytest.fixture
    def manifest_rows(self) -> list[tuple[str, str]]:
        # keep test images 0-5 of each class (6 of 10); 6-9 play the role of near-duplicates
        return [(f"test/{cls}/{i}.jpg", cls) for cls in EXPECTED_CLASSES for i in range(6)]

    @pytest.fixture
    def outputs(self, presplit_dataset, manifest_rows, tmp_path):
        manifest = write_manifest(tmp_path / "manifest.csv", manifest_rows)
        out_dir = tmp_path / "out"
        result = run_make_splits(
            "--data-dir", str(presplit_dataset), "--presplit",
            "--clean-test-manifest", str(manifest), "--output-dir", str(out_dir),
        )
        assert result.returncode == 0, result.stderr
        return (result, read_csv(out_dir / "global_test.csv"),
                read_csv(out_dir / "trainable_pool.csv"))

    def test_test_equals_manifest(self, outputs, manifest_rows):
        _, test, _ = outputs
        assert sorted((r["path"], r["label"]) for r in test) == sorted(manifest_rows)
        assert len(test) == 30

    def test_pool_is_train_plus_val(self, outputs):
        _, _, pool = outputs
        assert len(pool) == 5 * (30 + 10)
        assert {r["path"].split("/")[0] for r in pool} == {"train", "val"}
        assert {r["label"] for r in pool} == set(EXPECTED_CLASSES)
        assert all(r["path"].split("/")[1] == r["label"] for r in pool)

    def test_excluded_test_images_are_nowhere(self, outputs):
        result, test, pool = outputs
        written = {r["path"] for r in test} | {r["path"] for r in pool}
        excluded = {f"test/{cls}/{i}.jpg" for cls in EXPECTED_CLASSES for i in range(6, 10)}
        assert written.isdisjoint(excluded)
        assert {r["path"] for r in test}.isdisjoint({r["path"] for r in pool})
        assert "Excluded test/ images:             20" in result.stdout

    def test_forward_slashes(self, outputs):
        _, test, pool = outputs
        assert all("\\" not in r["path"] and r["path"].count("/") == 2 for r in test + pool)

    def test_missing_path_fails(self, presplit_dataset, manifest_rows, tmp_path):
        rows = manifest_rows + [("test/Melanoma/does_not_exist.jpg", "Melanoma")]
        manifest = write_manifest(tmp_path / "manifest.csv", rows)
        result = run_make_splits(
            "--data-dir", str(presplit_dataset), "--presplit",
            "--clean-test-manifest", str(manifest), "--output-dir", str(tmp_path / "out"),
        )
        assert result.returncode != 0
        assert "does_not_exist.jpg" in result.stderr
        assert not (tmp_path / "out" / "global_test.csv").exists()

    def test_path_outside_test_fails(self, presplit_dataset, manifest_rows, tmp_path):
        rows = manifest_rows + [("train/Melanoma/0.jpg", "Melanoma")]
        manifest = write_manifest(tmp_path / "manifest.csv", rows)
        result = run_make_splits(
            "--data-dir", str(presplit_dataset), "--presplit",
            "--clean-test-manifest", str(manifest), "--output-dir", str(tmp_path / "out"),
        )
        assert result.returncode != 0
        assert "not a relative path under test/" in result.stderr

    def test_label_folder_mismatch_fails(self, presplit_dataset, manifest_rows, tmp_path):
        rows = manifest_rows[1:] + [(manifest_rows[0][0], "Tinea")]  # BCC image labelled Tinea
        manifest = write_manifest(tmp_path / "manifest.csv", rows)
        result = run_make_splits(
            "--data-dir", str(presplit_dataset), "--presplit",
            "--clean-test-manifest", str(manifest), "--output-dir", str(tmp_path / "out"),
        )
        assert result.returncode != 0
        assert "disagrees with folder" in result.stderr

    def test_requires_presplit(self, presplit_dataset, manifest_rows, tmp_path):
        manifest = write_manifest(tmp_path / "manifest.csv", manifest_rows)
        result = run_make_splits(
            "--data-dir", str(presplit_dataset),
            "--clean-test-manifest", str(manifest), "--output-dir", str(tmp_path / "out"),
        )
        assert result.returncode != 0
        assert "requires --presplit" in result.stderr

    def test_random_mode_also_writes_forward_slashes(self, presplit_dataset, tmp_path):
        out_dir = tmp_path / "out"
        result = run_make_splits(
            "--data-dir", str(presplit_dataset), "--presplit", "--output-dir", str(out_dir),
        )
        assert result.returncode == 0, result.stderr
        rows = read_csv(out_dir / "global_test.csv") + read_csv(out_dir / "trainable_pool.csv")
        assert len(rows) == 250
        assert all("\\" not in r["path"] for r in rows)


def test_committed_clean_manifest_is_565():
    """The committed source manifest is the paper's 565-image de-duplicated test set."""
    rows = read_csv(REPO_ROOT / "data" / "splits" / "source" / "test_clean_565.csv")
    assert len(rows) == 565
    assert len({r["path"] for r in rows}) == 565
    assert all(r["path"].startswith("test/") and "\\" not in r["path"] for r in rows)
    assert all(r["path"].split("/")[1] == r["label"] for r in rows)
    counts = {c: sum(1 for r in rows if r["label"] == c) for c in EXPECTED_CLASSES}
    assert counts == {"Basal_Cell_Carcinoma": 106, "Eczema": 111, "Keratosis": 133,
                      "Melanoma": 124, "Tinea": 91}
    assert [r["path"] for r in rows] == sorted(r["path"] for r in rows)
