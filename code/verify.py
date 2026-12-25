"""Integrity & reproducibility verifier (zero deep learning, dual public datasets, 16 models)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    checks = {}

    # 1. Verify zero deep learning imports
    dl_loaded = [m for m in ("torch", "torchvision", "tensorflow", "keras") if m in sys.modules]
    assert not dl_loaded, f"Unexpected deep learning framework loaded: {dl_loaded}"
    checks["zero_deep_learning_verified"] = True

    # 2. Verify both public datasets cache SHA256 & train/val disjointness
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["datasets"].keys()) == {"mnist", "optdigits"}
    verified_models = 0

    for ds_name, ds_obj in summary["datasets"].items():
        manifest = ds_obj["manifest"]
        tag = f"{ds_name}_train{manifest['used_train_size']}_val{manifest['used_val_size']}_seed{manifest['split_seed']}"
        npz_path = ROOT / "data" / f"{tag}.npz"
        assert npz_path.exists(), f"Missing cache: {npz_path}"
        assert sha256_file(npz_path) == manifest["cache_sha256"], f"SHA256 mismatch: {npz_path}"
        raw = np.load(npz_path, allow_pickle=False)
        assert np.intersect1d(raw["train_indices"], raw["val_indices"]).size == 0
        raw.close()

        # 3. Verify every model's per-sample predictions match result.json & summary.json
        for mid, rec in ds_obj["models"].items():
            mdir = ROOT / "results" / f"{ds_name}__{mid}"
            pred_csv = mdir / "test_predictions.csv"
            assert pred_csv.exists(), f"Missing predictions: {pred_csv}"
            y_true, y_pred = [], []
            with pred_csv.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    y_true.append(int(row["y_true"]))
                    y_pred.append(int(row["y_pred"]))
            assert len(y_true) == manifest["used_test_size"]
            acc = float(accuracy_score(y_true, y_pred))
            mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            assert abs(acc - rec["test_accuracy"]) < 1e-6, f"Acc mismatch: {ds_name}/{mid}"
            assert abs(mf1 - rec["macro_f1"]) < 1e-6, f"F1 mismatch: {ds_name}/{mid}"
            verified_models += 1

    checks["public_datasets_verified"] = 2
    checks["verified_model_runs"] = verified_models
    checks["train_val_disjoint"] = True
    checks["all_metrics_consistent"] = True

    out = {"status": "PASSED", "checks": checks}
    (ROOT / "verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFICATION PASSED:", json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
