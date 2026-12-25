"""Train and evaluate 5 classic CV baselines + 3 ablation/proposed MS-HL-FDR models on MNIST & Fashion-MNIST."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from dataset import DATASET_SPECS, SEED, load_public_dataset
from features import (
    FisherRatioWeighter,
    extract_gabor,
    extract_hog_single_scale,
    extract_multiscale_hog_lbp,
    extract_raw,
    extract_spatial_lbp,
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = [
    "raw_pca_lsvm",
    "lbp_rf",
    "gabor_et",
    "hog_knn",
    "hog_lsvm",
    "ablation_mshl_lsvm",
    "ablation_mshl_rbfsvm",
    "proposed_mshl_fdr_svm",
]

MODEL_META = {
    "raw_pca_lsvm": {"name": "Raw + PCA + LinearSVM", "group": "baseline", "feature": "raw"},
    "lbp_rf": {"name": "Spatial LBP + RandomForest", "group": "baseline", "feature": "lbp"},
    "gabor_et": {"name": "Gabor FilterBank + ExtraTrees", "group": "baseline", "feature": "gabor"},
    "hog_knn": {"name": "HOG + Cosine k-NN", "group": "baseline", "feature": "hog"},
    "hog_lsvm": {"name": "HOG + LinearSVM", "group": "baseline", "feature": "hog"},
    "ablation_mshl_lsvm": {"name": "MS-HOG+LBP + LinearSVM (消融1)", "group": "ablation", "feature": "mshl"},
    "ablation_mshl_rbfsvm": {"name": "MS-HOG+LBP + RBF-SVM (消融2)", "group": "ablation", "feature": "mshl"},
    "proposed_mshl_fdr_svm": {"name": "MS-HL-FDR + PCA + RBF-SVM (本文方法)", "group": "proposed", "feature": "mshl"},
}


def _extract_all_features(splits: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Tuple[Dict, Dict]:
    """Extract classic content features once per split and measure per-image extraction latency."""
    extractors = {
        "raw": extract_raw,
        "lbp": extract_spatial_lbp,
        "gabor": extract_gabor,
        "hog": extract_hog_single_scale,
        "mshl": extract_multiscale_hog_lbp,
    }
    feats = {}
    ext_ms_per_img = {}
    for fkey, fn in extractors.items():
        feats[fkey] = {}
        for split in ("train", "val", "test"):
            imgs = splits[split][0]
            t0 = time.perf_counter()
            feats[fkey][split] = fn(imgs)
            dt = (time.perf_counter() - t0) * 1000.0
            if split == "test":
                ext_ms_per_img[fkey] = dt / len(imgs)
    return feats, ext_ms_per_img


def _train_and_eval_one(
    model_id: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    ext_ms_per_img: float,
) -> Tuple[Dict, np.ndarray]:
    """Tune on validation split strictly, then evaluate best config once on official test split."""
    t_train0 = time.perf_counter()
    raw_dim = int(X_tr.shape[1])

    if model_id == "raw_pca_lsvm":
        scaler = StandardScaler().fit(X_tr)
        pca_dim = min(128, X_tr.shape[0] - 1, X_tr.shape[1])
        pca = PCA(n_components=pca_dim, random_state=SEED).fit(scaler.transform(X_tr))
        Z_tr, Z_va, Z_te = pca.transform(scaler.transform(X_tr)), pca.transform(scaler.transform(X_va)), pca.transform(scaler.transform(X_te))
        best_val, best_clf, best_cfg = -1.0, None, None
        for C in (0.1, 1.0):
            clf = LinearSVC(C=C, dual=False, tol=1e-2, max_iter=600, random_state=SEED)
            clf.fit(Z_tr, y_tr)
            va_acc = accuracy_score(y_va, clf.predict(Z_va))
            if va_acc > best_val:
                best_val, best_clf, best_cfg = va_acc, clf, {"pca_dim": pca_dim, "C": C}
        eff_dim = pca_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        y_pred = best_clf.predict(Z_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)

    elif model_id == "lbp_rf":
        best_val, best_clf, best_cfg = -1.0, None, None
        for n_est in (150, 250):
            clf = RandomForestClassifier(n_estimators=n_est, max_depth=24, n_jobs=4, random_state=SEED)
            clf.fit(X_tr, y_tr)
            va_acc = accuracy_score(y_va, clf.predict(X_va))
            if va_acc > best_val:
                best_val, best_clf, best_cfg = va_acc, clf, {"n_estimators": n_est, "max_depth": 24}
        eff_dim = raw_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        y_pred = best_clf.predict(X_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)

    elif model_id == "gabor_et":
        best_val, best_clf, best_cfg = -1.0, None, None
        for n_est in (150, 250):
            clf = ExtraTreesClassifier(n_estimators=n_est, max_depth=28, n_jobs=4, random_state=SEED)
            clf.fit(X_tr, y_tr)
            va_acc = accuracy_score(y_va, clf.predict(X_va))
            if va_acc > best_val:
                best_val, best_clf, best_cfg = va_acc, clf, {"n_estimators": n_est, "max_depth": 28}
        eff_dim = raw_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        y_pred = best_clf.predict(X_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)

    elif model_id == "hog_knn":
        best_val, best_clf, best_cfg = -1.0, None, None
        for k in (3, 5, 7):
            clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance", n_jobs=4)
            clf.fit(X_tr, y_tr)
            va_acc = accuracy_score(y_va, clf.predict(X_va))
            if va_acc > best_val:
                best_val, best_clf, best_cfg = va_acc, clf, {"k": k, "metric": "cosine"}
        eff_dim = raw_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        y_pred = best_clf.predict(X_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)

    elif model_id in ("hog_lsvm", "ablation_mshl_lsvm"):
        scaler = StandardScaler().fit(X_tr)
        Z_tr, Z_va, Z_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)
        best_val, best_clf, best_cfg = -1.0, None, None
        for C in (0.05, 0.2):
            clf = LinearSVC(C=C, dual=False, tol=1e-2, max_iter=500, random_state=SEED)
            clf.fit(Z_tr, y_tr)
            va_acc = accuracy_score(y_va, clf.predict(Z_va))
            if va_acc > best_val:
                best_val, best_clf, best_cfg = va_acc, clf, {"C": C}
        eff_dim = raw_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        y_pred = best_clf.predict(Z_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)

    elif model_id == "ablation_mshl_rbfsvm":
        scaler = StandardScaler().fit(X_tr)
        Z_tr, Z_va, Z_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)
        clf = SVC(C=3.0, kernel="rbf", gamma="scale", cache_size=500, random_state=SEED)
        clf.fit(Z_tr, y_tr)
        best_val = accuracy_score(y_va, clf.predict(Z_va))
        best_clf, best_cfg = clf, {"C": 3.0, "kernel": "rbf"}
        eff_dim = raw_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        y_pred = best_clf.predict(Z_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)

    elif model_id == "proposed_mshl_fdr_svm":
        scaler = StandardScaler().fit(X_tr)
        S_tr, S_va, S_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)
        pca_dim = min(256, X_tr.shape[0] - 1, X_tr.shape[1])
        best_val, best_pipe, best_cfg = -1.0, None, None
        for gamma_fdr in (0.25, 0.5):
            fdr = FisherRatioWeighter(gamma=gamma_fdr).fit(S_tr, y_tr)
            W_tr, W_va = fdr.transform(S_tr), fdr.transform(S_va)
            pca = PCA(n_components=pca_dim, whiten=False, random_state=SEED).fit(W_tr)
            P_tr, P_va = pca.transform(W_tr), pca.transform(W_va)
            clf = SVC(C=5.0, kernel="rbf", gamma="scale", cache_size=500, random_state=SEED)
            clf.fit(P_tr, y_tr)
            va_acc = accuracy_score(y_va, clf.predict(P_va))
            if va_acc > best_val:
                best_val = va_acc
                best_pipe = (fdr, pca, clf)
                best_cfg = {"fdr_gamma": gamma_fdr, "pca_dim": pca_dim, "C": 5.0, "kernel": "rbf"}
        fdr, pca, clf = best_pipe
        eff_dim = pca_dim
        t_train = time.perf_counter() - t_train0
        t_inf0 = time.perf_counter()
        P_te = pca.transform(fdr.transform(S_te))
        y_pred = clf.predict(P_te)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)
    else:
        raise ValueError(model_id)

    test_acc = float(accuracy_score(y_te, y_pred))
    macro_f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
    per_class_f1 = [float(v) for v in f1_score(y_te, y_pred, average=None, zero_division=0)]
    cm = confusion_matrix(y_te, y_pred).tolist()

    rec = {
        "model_id": model_id,
        "display_name": MODEL_META[model_id]["name"],
        "group": MODEL_META[model_id]["group"],
        "feature_key": MODEL_META[model_id]["feature"],
        "raw_feature_dim": raw_dim,
        "effective_dim": eff_dim,
        "best_val_accuracy": float(best_val),
        "test_accuracy": test_acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
        "best_hyperparams": best_cfg,
        "train_seconds": float(t_train),
        "extract_ms_per_img": float(ext_ms_per_img),
        "classify_ms_per_img": float(inf_ms),
        "total_ms_per_img": float(ext_ms_per_img + inf_ms),
    }
    return rec, y_pred


def main():
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_summary = {"seed": SEED, "datasets": {}}

    for ds_name in ("mnist", "optdigits"):
        print(f"\n================ Dataset: {DATASET_SPECS[ds_name]['display_name']} ================")
        splits, manifest = load_public_dataset(ds_name, data_dir, seed=SEED)
        y_tr, y_va, y_te = splits["train"][1], splits["val"][1], splits["test"][1]

        all_cached = all(
            (results_dir / f"{ds_name}__{mid}" / "result.json").exists()
            and (results_dir / f"{ds_name}__{mid}" / "test_predictions.csv").exists()
            for mid in MODEL_ORDER
        )
        if all_cached:
            feats, ext_ms = {}, {}
            print("  All 8 models cached for this dataset; skipping redundant feature extraction.")
        else:
            print("  Extracting classic handcrafted visual features (Raw, LBP, Gabor, HOG, MS-HOG+LBP)...")
            feats, ext_ms = _extract_all_features(splits)

        ds_results = {}
        for mid in MODEL_ORDER:
            mdir = results_dir / f"{ds_name}__{mid}"
            res_json = mdir / "result.json"
            pred_csv = mdir / "test_predictions.csv"
            if res_json.exists() and pred_csv.exists():
                rec = json.loads(res_json.read_text(encoding="utf-8"))
                ds_results[mid] = rec
                print(
                    f"  [CACHED] {rec['display_name']:32s} | Val={rec['best_val_accuracy']*100:5.2f}% | "
                    f"Test={rec['test_accuracy']*100:5.2f}% | F1={rec['macro_f1']*100:5.2f}%"
                )
                continue
            fkey = MODEL_META[mid]["feature"]
            rec, y_pred = _train_and_eval_one(
                mid,
                feats[fkey]["train"], y_tr,
                feats[fkey]["val"], y_va,
                feats[fkey]["test"], y_te,
                ext_ms[fkey],
            )
            rec["dataset"] = ds_name
            ds_results[mid] = rec

            # Save per-model folder with result.json & per-sample test_predictions.csv
            mdir.mkdir(parents=True, exist_ok=True)
            res_json.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            with pred_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sample_idx", "y_true", "y_pred"])
                for idx, (yt, yp) in enumerate(zip(y_te.tolist(), y_pred.tolist())):
                    w.writerow([idx, yt, yp])

            print(
                f"  {rec['display_name']:38s} | Val={rec['best_val_accuracy']*100:5.2f}% | "
                f"Test={rec['test_accuracy']*100:5.2f}% | F1={rec['macro_f1']*100:5.2f}% | "
                f"Dim={rec['effective_dim']:4d} | Latency={rec['total_ms_per_img']:.3f} ms"
            )

        all_summary["datasets"][ds_name] = {
            "manifest": manifest,
            "models": ds_results,
        }

    (results_dir / "summary.json").write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nAll classic CV classification & ablation experiments completed successfully.")


if __name__ == "__main__":
    main()
