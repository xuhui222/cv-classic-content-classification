"""Classic handcrafted visual content descriptors (resolution-adaptive for 28x28 & 64x64) and FDR weighter."""
from __future__ import annotations

from typing import List

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def extract_raw(images: np.ndarray) -> np.ndarray:
    """Normalized raw pixel intensities."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def _spatial_lbp_single(img: np.ndarray, radius: int, n_points: int, grid: int) -> np.ndarray:
    lbp = local_binary_pattern(img, P=n_points, R=radius, method="uniform")
    n_bins = n_points + 2
    h, w = img.shape
    sh, sw = h // grid, w // grid
    feats = []
    for r in range(grid):
        for c in range(grid):
            patch = lbp[r * sh : (r + 1) * sh, c * sw : (c + 1) * sw]
            hist, _ = np.histogram(patch.ravel(), bins=n_bins, range=(0, n_bins))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-7
            feats.append(hist)
    return np.concatenate(feats, axis=0)


def extract_spatial_lbp(images: np.ndarray) -> np.ndarray:
    """Multi-radius spatial-grid Uniform LBP texture descriptor (2x2 for 28x28; 4x4 for 64x64)."""
    grid = 4 if images.shape[1] >= 64 else 2
    out = []
    for img in images:
        f1 = _spatial_lbp_single(img, radius=1, n_points=8, grid=grid)
        f2 = _spatial_lbp_single(img, radius=2, n_points=16, grid=grid)
        out.append(np.concatenate([f1, f2], axis=0))
    return np.asarray(out, dtype=np.float32)


def _build_gabor_bank() -> List[np.ndarray]:
    kernels = []
    for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for lambd, sigma in ((4.0, 1.8), (7.0, 2.8), (11.0, 4.0)):
            kern = cv2.getGaborKernel((9, 9), sigma=sigma, theta=theta, lambd=lambd, gamma=0.5, psi=0.0, ktype=cv2.CV_32F)
            kern /= np.sum(np.abs(kern)) + 1e-7
            kernels.append(kern)
    return kernels


_GABOR_KERNELS = _build_gabor_bank()


def extract_gabor(images: np.ndarray) -> np.ndarray:
    """Multi-scale multi-orientation Gabor filter bank energy (mean & std on spatial grid)."""
    h, w = images.shape[1], images.shape[2]
    grid = 4 if h >= 64 else 2
    sh, sw = h // grid, w // grid
    out = []
    for img in images:
        f_img = img.astype(np.float32) / 255.0
        feats = []
        for kern in _GABOR_KERNELS:
            resp = np.abs(cv2.filter2D(f_img, cv2.CV_32F, kern))
            for r in range(grid):
                for c in range(grid):
                    patch = resp[r * sh : (r + 1) * sh, c * sw : (c + 1) * sw]
                    feats.append(float(patch.mean()))
                    feats.append(float(patch.std()))
        out.append(feats)
    return np.asarray(out, dtype=np.float32)


def extract_hog_single_scale(images: np.ndarray) -> np.ndarray:
    """Classic single-scale HOG descriptor (cell=7x7 for 28x28; cell=16x16 for 64x64)."""
    cell = (16, 16) if images.shape[1] >= 64 else (7, 7)
    out = [
        hog(
            img,
            orientations=9,
            pixels_per_cell=cell,
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        for img in images
    ]
    return np.asarray(out, dtype=np.float32)


def extract_multiscale_hog_lbp(images: np.ndarray) -> np.ndarray:
    """Proposed complementary content representation: Fine HOG + Coarse HOG + Spatial Uniform-LBP."""
    is_large = images.shape[1] >= 64
    fine_cell = (8, 8) if is_large else (4, 4)
    coarse_cell = (16, 16) if is_large else (7, 7)
    grid = 4 if is_large else 2
    out = []
    for img in images:
        h_fine = hog(
            img, orientations=9, pixels_per_cell=fine_cell, cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True,
        )
        h_coarse = hog(
            img, orientations=9, pixels_per_cell=coarse_cell, cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True,
        )
        lbp_f1 = _spatial_lbp_single(img, radius=1, n_points=8, grid=grid)
        lbp_f2 = _spatial_lbp_single(img, radius=2, n_points=16, grid=grid)
        h_fine = h_fine / (np.linalg.norm(h_fine) + 1e-7)
        h_coarse = h_coarse / (np.linalg.norm(h_coarse) + 1e-7)
        lbp_vec = np.concatenate([lbp_f1, lbp_f2], axis=0)
        lbp_vec = lbp_vec / (np.linalg.norm(lbp_vec) + 1e-7)
        out.append(np.concatenate([h_fine, h_coarse, lbp_vec], axis=0))
    return np.asarray(out, dtype=np.float32)


class FisherRatioWeighter:
    """Analytical Fisher Discriminant Ratio (FDR) feature-dimension adaptive weighter (zero backpropagation)."""

    def __init__(self, gamma: float = 0.5, eps: float = 1e-6):
        self.gamma = gamma
        self.eps = eps
        self.weights_: np.ndarray | None = None
        self.fdr_scores_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FisherRatioWeighter":
        X = np.asarray(X, dtype=np.float64)
        classes = np.unique(y)
        global_mean = X.mean(axis=0)
        sb = np.zeros(X.shape[1], dtype=np.float64)
        sw = np.zeros(X.shape[1], dtype=np.float64)
        for c in classes:
            xc = X[y == c]
            mc = xc.mean(axis=0)
            sb += len(xc) * (mc - global_mean) ** 2
            sw += np.sum((xc - mc) ** 2, axis=0)
        fdr = sb / (sw + self.eps)
        w = np.power(fdr + 1e-4, self.gamma)
        w = w / (np.mean(w) + self.eps)
        self.fdr_scores_ = fdr.astype(np.float32)
        self.weights_ = w.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("FisherRatioWeighter must be fitted before transform")
        return (X * self.weights_[None, :]).astype(np.float32)
