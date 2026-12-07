# data/splits/source

Hand-curated inputs to `scripts/make_splits.py`. Files here are committed; the
generated CSVs one level up (`global_test.csv`, `trainable_pool.csv`, `shards/`)
are derived from them.

## test_clean_565.csv

The 565-image de-duplicated test set, the same set the ensemble paper uses as
its primary basis for reported metrics. Columns `path,label`; paths are relative
to the IPD dataset root (`IPD_Datasets_Final_Split/`), use forward slashes, and
are sorted.

| Class | Images |
|---|---|
| Basal_Cell_Carcinoma | 106 |
| Eczema | 111 |
| Keratosis | 133 |
| Melanoma | 124 |
| Tinea | 91 |
| **Total** | **565** |

**Provenance.**

- Produced by `paper/experiments/02_dedup_phash.ipynb` (cell "Clean test
  manifest"), run on Kaggle over all 6,655 images of the 5 paper classes
  (train 5,180 / val 748 / test 727).
- Each image gets a 64-bit pHash and a 64-bit dHash (`imagehash`, hash_size=8).
  A test image is removed when it has any train or val image with
  `min(pHash distance, dHash distance) <= 5` (Hamming). Note that the threshold applies to the
  **minimum of the two hashes**, not to pHash alone. Using pHash alone removes
  only 51 images. This was checked against the stored hashes.
- Result: 162 of 727 test images removed (22.3%), 565 kept.
- The notebook wrote `test_clean_manifest.csv` with absolute Kaggle paths
  (`/kaggle/input/datasets/jainmanav20/ipd-skin-dataset/IPD_Datasets_Final_Split/test/...`)
  and a `cls` column (sha256 `df84dbac5f61b5631b3c68a5e726d289ebdf2557cfec30abe84f2ae62a4867c8`).
  This file is that manifest with the prefix up to `IPD_Datasets_Final_Split/`
  stripped and `cls` renamed to `label`. No row was added, dropped or relabelled.
  The original sits outside git in the main checkout at
  `.nb1out/val_dedup_results/test_clean_manifest.csv`, next to `dup_summary.json`,
  `dup_pairs.csv` and `image_hashes.csv`.
- Checks run on conversion: 565 unique rows, all under `test/`, label equals
  folder name, every path exists in a local copy of the dataset, and
  recomputing "test minus images with min-distance <= 5 to train/val" from
  `image_hashes.csv` reproduces exactly this set.

**How it is used.** `make_splits.py --presplit --clean-test-manifest
data/splits/source/test_clean_565.csv` makes the global test set exactly these
565 rows. The trainable pool is every image under `train/` and `val/` (5,928).
The 162 removed test images are not used anywhere, so the training data matches
the ensemble backbones' data.

**Not addressed.** Near-duplicates *inside* the pool (2,222 train-val pairs at
d<=5) are left in place. They can land in different federated shards. This
does not leak into the test set.
