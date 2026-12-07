"""Create canonical train/val/test split manifests from the raw dataset.

Usage:
    python scripts/make_splits.py --data-dir <path-to-dataset-root>

The dataset root should contain class-named subdirectories, each holding images:
    <data-dir>/
        Basal_Cell_Carcinoma/
        Eczema/
        Keratosis/
        Melanoma/
        Tinea/

If the dataset is already split into train/val/test folders (the Colab layout),
pass --presplit and the script expects:
    <data-dir>/train/<class>/...
    <data-dir>/val/<class>/...
    <data-dir>/test/<class>/...

Two ways to choose the test set in --presplit mode:

  default (random)   pool all train/val/test images and draw a fresh stratified
                     ~15% test set. No near-duplicate removal, so near-duplicates
                     of test images can remain in the pool.
  --clean-test-manifest PATH
                     test = exactly the rows of PATH (a `path,label` CSV, paths
                     relative to --data-dir, all under test/). The pool is every
                     image under train/ and val/. Images under test/ that are not
                     in the manifest are excluded from both outputs. This is how
                     the 565-image de-duplicated test set is built:
                         python scripts/make_splits.py --data-dir <root> --presplit
                             --clean-test-manifest data/splits/source/test_clean_565.csv

Outputs:
    data/splits/global_test.csv     - holdout (never used for training)
    data/splits/trainable_pool.csv  - used for centralized or federated training

Each CSV has columns: path, label. Paths are relative to --data-dir with forward slashes.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

EXPECTED_CLASSES = {"Basal_Cell_Carcinoma", "Eczema", "Keratosis", "Melanoma", "Tinea"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
TEST_FRACTION = 0.15
SEED = 42


def collect_flat(data_dir: Path) -> list[tuple[str, str]]:
    """Collect (relative_path, label) from a flat class-folder layout."""
    samples = []
    for cls_dir in sorted(data_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = cls_dir.name
        if label not in EXPECTED_CLASSES:
            print(f"  [skip] unexpected directory: {label}")
            continue
        for img in sorted(cls_dir.rglob("*")):
            if img.suffix.lower() in IMAGE_EXTS:
                samples.append((img.relative_to(data_dir).as_posix(), label))
    return samples


def collect_presplit(
    data_dir: Path, splits: tuple[str, ...] = ("train", "val", "test")
) -> list[tuple[str, str]]:
    """Collect from train/val/test subdirectories, flattening them."""
    samples = []
    for split in splits:
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"  [warn] {split}/ not found, skipping")
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = cls_dir.name
            if label not in EXPECTED_CLASSES:
                print(f"  [skip] unexpected directory: {split}/{label}")
                continue
            for img in sorted(cls_dir.rglob("*")):
                if img.suffix.lower() in IMAGE_EXTS:
                    rel = img.relative_to(data_dir).as_posix()
                    samples.append((rel, label))
    return samples


def stratified_split(
    samples: list[tuple[str, str]], test_frac: float, seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Stratified split into (trainable_pool, global_test)."""
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for path, label in samples:
        by_class[label].append((path, label))

    pool, test = [], []
    for label in sorted(by_class):
        items = by_class[label]
        rng.shuffle(items)
        n_test = max(1, int(len(items) * test_frac))
        test.extend(items[:n_test])
        pool.extend(items[n_test:])
    return pool, test


def read_manifest(path: Path) -> list[tuple[str, str]]:
    """Read a `path,label` manifest. Backslashes are normalised to forward slashes."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"path", "label"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: expected columns 'path,label', got {reader.fieldnames}")
        return [(row["path"].strip().replace("\\", "/"), row["label"].strip()) for row in reader]


def clean_manifest_split(
    data_dir: Path, manifest: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """Fixed test set from a manifest; pool = everything under train/ and val/.

    Returns (pool, test, excluded_test, errors). `excluded_test` are images under
    test/ that the manifest leaves out; they go into neither output. Any error
    means the manifest cannot be trusted and the caller must abort.
    """
    errors: list[str] = []
    seen: set[str] = set()
    for rel, label in manifest:
        parts = rel.split("/")
        if rel in seen:
            errors.append(f"duplicate manifest row: {rel}")
        seen.add(rel)
        if len(parts) < 3 or parts[0] != "test" or ".." in parts:
            errors.append(f"not a relative path under test/<class>/: {rel}")
            continue
        if label not in EXPECTED_CLASSES:
            errors.append(f"unexpected label {label!r}: {rel}")
        if parts[1] != label:
            errors.append(f"label {label!r} disagrees with folder {parts[1]!r}: {rel}")
        if not (data_dir / rel).is_file():
            errors.append(f"does not exist under --data-dir: {rel}")

    test_on_disk = collect_presplit(data_dir, ("test",))
    on_disk = {p for p, _ in test_on_disk}
    for rel in sorted(seen - on_disk):
        if (data_dir / rel).is_file():  # exists, but has a non-image extension or odd location
            errors.append(f"exists but is not a collectable test image: {rel}")

    # Sort as plain strings: Path ordering is case-insensitive on Windows and
    # case-sensitive on Linux, and the shard script shuffles in file order, so an
    # OS-dependent order here would give different shards on Kaggle and locally.
    test = sorted(set(manifest))
    excluded = sorted((p, lab) for p, lab in test_on_disk if p not in seen)
    pool = sorted(collect_presplit(data_dir, ("train", "val")))
    return pool, test, excluded, errors


def write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create canonical data split manifests.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Root of the image dataset")
    parser.add_argument("--presplit", action="store_true",
                        help="Dataset has train/val/test subdirectories")
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"),
                        help="Where to write the CSVs (default: data/splits)")
    parser.add_argument("--test-fraction", type=float, default=TEST_FRACTION,
                        help=f"Fraction for global test set (default: {TEST_FRACTION})")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--clean-test-manifest", type=Path, default=None,
                        help="Fixed test set: a path,label CSV of images under test/ "
                             "(requires --presplit). Pool = all of train/ + val/; "
                             "test/ images not in the manifest are excluded.")
    args = parser.parse_args()
    if args.clean_test_manifest is not None and not args.presplit:
        parser.error("--clean-test-manifest requires --presplit")

    if not args.data_dir.exists():
        print(f"Error: {args.data_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    if args.clean_test_manifest is not None:
        run_clean_manifest(args)
        return

    print(f"Collecting images from {args.data_dir} ({'presplit' if args.presplit else 'flat'})...")
    if args.presplit:
        samples = collect_presplit(args.data_dir)
    else:
        samples = collect_flat(args.data_dir)

    if not samples:
        print("Error: no images found", file=sys.stderr)
        sys.exit(1)

    found_classes = sorted(set(label for _, label in samples))
    missing = EXPECTED_CLASSES - set(found_classes)
    if missing:
        print(f"Error: missing classes: {missing}", file=sys.stderr)
        sys.exit(1)

    print(f"Total images: {len(samples)}")
    for cls in found_classes:
        n = sum(1 for _, l in samples if l == cls)
        print(f"  {cls:<25} {n:>5}")

    pool, test = stratified_split(samples, args.test_fraction, args.seed)

    pool_path = args.output_dir / "trainable_pool.csv"
    test_path = args.output_dir / "global_test.csv"
    write_csv(pool_path, pool)
    write_csv(test_path, test)

    print(f"\nTrainable pool: {len(pool):>5} -> {pool_path}")
    print(f"Global test:    {len(test):>5} -> {test_path}")

    print("\nPer-class breakdown:")
    print(f"  {'Class':<25} {'Pool':>6} {'Test':>6}")
    for cls in found_classes:
        np_ = sum(1 for _, l in pool if l == cls)
        nt = sum(1 for _, l in test if l == cls)
        print(f"  {cls:<25} {np_:>6} {nt:>6}")


def run_clean_manifest(args: argparse.Namespace) -> None:
    if not args.clean_test_manifest.exists():
        print(f"Error: manifest {args.clean_test_manifest} does not exist", file=sys.stderr)
        sys.exit(1)
    try:
        manifest = read_manifest(args.clean_test_manifest)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if not manifest:
        print(f"Error: manifest {args.clean_test_manifest} has no rows", file=sys.stderr)
        sys.exit(1)

    print(f"Collecting images from {args.data_dir} (presplit, fixed test = {args.clean_test_manifest})...")
    pool, test, excluded, errors = clean_manifest_split(args.data_dir, manifest)
    if errors:
        print(f"Error: {len(errors)} manifest problem(s):", file=sys.stderr)
        for e in errors[:20]:
            print(f"  {e}", file=sys.stderr)
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more", file=sys.stderr)
        sys.exit(1)

    missing = EXPECTED_CLASSES - {label for _, label in pool}
    if missing:
        print(f"Error: pool is missing classes: {missing}", file=sys.stderr)
        sys.exit(1)
    overlap = {p for p, _ in pool} & {p for p, _ in test}
    if overlap:  # impossible by construction (pool is train/val, test is test/); guard anyway
        print(f"Error: {len(overlap)} paths in both pool and test", file=sys.stderr)
        sys.exit(1)

    pool_path = args.output_dir / "trainable_pool.csv"
    test_path = args.output_dir / "global_test.csv"
    write_csv(pool_path, pool)
    write_csv(test_path, test)

    print(f"\nTrainable pool (train/ + val/): {len(pool):>5} -> {pool_path}")
    print(f"Global test (manifest):         {len(test):>5} -> {test_path}")
    print(f"Excluded test/ images:          {len(excluded):>5} (not in manifest; in neither output)")

    classes = sorted(EXPECTED_CLASSES)
    print("\nPer-class breakdown:")
    print(f"  {'Class':<25} {'Pool':>6} {'Test':>6} {'Excl':>6}")
    for cls in classes:
        np_ = sum(1 for _, lab in pool if lab == cls)
        nt = sum(1 for _, lab in test if lab == cls)
        ne = sum(1 for _, lab in excluded if lab == cls)
        print(f"  {cls:<25} {np_:>6} {nt:>6} {ne:>6}")


if __name__ == "__main__":
    main()
