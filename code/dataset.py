"""Two public CV benchmark datasets (MNIST & UCI OptDigits) with offline SHA256 reproducibility."""
from __future__ import annotations

import gzip
import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from sklearn.datasets import load_digits

SEED = 20261201

DATASET_SPECS = {
    "mnist": {
        "display_name": "MNIST",
        "zh_name": "MNIST 手写数字公开数据集",
        "source_ref": "https://yann.lecun.com/exdb/mnist/",
        "classes": [str(i) for i in range(10)],
        "files": {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        },
    },
    "optdigits": {
        "display_name": "UCI OptDigits",
        "zh_name": "UCI 光学手写数字识别公开数据集",
        "source_ref": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
        "classes": [str(i) for i in range(10)],
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {gz_path}")
        buf = f.read(num * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(num, rows, cols)


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {gz_path}")
        buf = f.read(num)
    return np.frombuffer(buf, dtype=np.uint8).astype(np.int64)


def load_public_dataset(
    name: str,
    data_dir: Path,
    seed: int = SEED,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict]:
    """Load official public dataset (MNIST or UCI OptDigits) with stratified splits & SHA256 manifest."""
    if name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {name}")
    spec = DATASET_SPECS[name]
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if name == "mnist":
        tag = f"mnist_train6000_val1000_seed{seed}"
        npz_path = data_dir / f"{tag}.npz"
        manifest_path = data_dir / f"{tag}.json"
        if not npz_path.exists() or not manifest_path.exists():
            raw_dir = data_dir / "raw" / "mnist"
            x_tr_all = _read_idx_images(raw_dir / spec["files"]["train_images"])
            y_tr_all = _read_idx_labels(raw_dir / spec["files"]["train_labels"])
            x_te = _read_idx_images(raw_dir / spec["files"]["test_images"])
            y_te = _read_idx_labels(raw_dir / spec["files"]["test_labels"])
            rng = np.random.default_rng(seed)
            ti, vi = [], []
            for c in range(10):
                ids = rng.permutation(np.flatnonzero(y_tr_all == c))
                ti.extend(ids[:600])
                vi.extend(ids[600:700])
            ti, vi = np.asarray(ti, dtype=np.int64), np.asarray(vi, dtype=np.int64)
            np.savez_compressed(
                npz_path,
                x_train=x_tr_all[ti], y_train=y_tr_all[ti],
                x_val=x_tr_all[vi], y_val=y_tr_all[vi],
                x_test=x_te, y_test=y_te,
                train_indices=ti, val_indices=vi,
            )
            manifest = {
                "dataset": "mnist",
                "display_name": spec["display_name"],
                "zh_name": spec["zh_name"],
                "source_ref": spec["source_ref"],
                "image_shape": [28, 28],
                "num_classes": 10,
                "used_train_size": 6000,
                "used_val_size": 1000,
                "used_test_size": 10000,
                "classes": spec["classes"],
                "split_seed": seed,
                "cache_sha256": _sha256(npz_path),
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    elif name == "optdigits":
        tag = f"optdigits_train1000_val250_seed{seed}"
        npz_path = data_dir / f"{tag}.npz"
        manifest_path = data_dir / f"{tag}.json"
        if not npz_path.exists() or not manifest_path.exists():
            ds = load_digits()
            # Raw UCI OptDigits is 8x8 (values 0..16); bicubic-upsample to 28x28 uint8 for unified feature grid
            raw_imgs = np.clip(np.round(ds.images / 16.0 * 255.0), 0, 255).astype(np.uint8)
            imgs = np.asarray([cv2.resize(im, (28, 28), interpolation=cv2.INTER_CUBIC) for im in raw_imgs], dtype=np.uint8)
            labels = ds.target.astype(np.int64)
            rng = np.random.default_rng(seed)
            ti, vi, tei = [], [], []
            for c in range(10):
                ids = rng.permutation(np.flatnonzero(labels == c))
                ti.extend(ids[:100])
                vi.extend(ids[100:125])
                tei.extend(ids[125:])
            ti = np.asarray(ti, dtype=np.int64)
            vi = np.asarray(vi, dtype=np.int64)
            tei = np.asarray(tei, dtype=np.int64)
            np.savez_compressed(
                npz_path,
                x_train=imgs[ti], y_train=labels[ti],
                x_val=imgs[vi], y_val=labels[vi],
                x_test=imgs[tei], y_test=labels[tei],
                train_indices=ti, val_indices=vi, test_indices=tei,
            )
            manifest = {
                "dataset": "optdigits",
                "display_name": spec["display_name"],
                "zh_name": spec["zh_name"],
                "source_ref": spec["source_ref"],
                "image_shape": [28, 28],
                "num_classes": 10,
                "used_train_size": int(len(ti)),
                "used_val_size": int(len(vi)),
                "used_test_size": int(len(tei)),
                "classes": spec["classes"],
                "split_seed": seed,
                "cache_sha256": _sha256(npz_path),
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if _sha256(npz_path) != manifest["cache_sha256"]:
        raise ValueError(f"Cache SHA256 mismatch for {npz_path}")

    raw = np.load(npz_path, allow_pickle=False)
    assert np.intersect1d(raw["train_indices"], raw["val_indices"]).size == 0
    if "test_indices" in raw:
        assert np.intersect1d(raw["train_indices"], raw["test_indices"]).size == 0
        assert np.intersect1d(raw["val_indices"], raw["test_indices"]).size == 0
    splits = {
        "train": (raw["x_train"].copy(), raw["y_train"].copy()),
        "val": (raw["x_val"].copy(), raw["y_val"].copy()),
        "test": (raw["x_test"].copy(), raw["y_test"].copy()),
    }
    raw.close()
    return splits, manifest
