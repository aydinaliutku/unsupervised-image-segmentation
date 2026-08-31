from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.filters import gabor
from skimage.segmentation import mark_boundaries, slic

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def minmax_normalize(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    mins = features.min(axis=0)
    spans = features.max(axis=0) - mins
    spans = np.where(spans == 0, 1.0, spans)
    return (features - mins) / spans


def kmeans(data: np.ndarray, k: int, tolerance: float = 1e-4, max_iterations: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if k <= 0 or k > len(data):
        raise ValueError("k must be between 1 and the number of samples")
    rng = np.random.default_rng(seed)
    centroids = data[rng.choice(len(data), size=k, replace=False)].copy()
    for _ in range(max_iterations):
        distances = np.linalg.norm(data[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)
        new_centroids = centroids.copy()
        for cluster_id in range(k):
            members = data[labels == cluster_id]
            if len(members):
                new_centroids[cluster_id] = members.mean(axis=0)
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tolerance:
            break
    distances = np.linalg.norm(data[:, None, :] - centroids[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1)
    return labels, centroids


def pixel_features(image_rgb: np.ndarray, include_spatial: bool) -> np.ndarray:
    h, w, _ = image_rgb.shape
    rgb = minmax_normalize(image_rgb.reshape(-1, 3))
    if not include_spatial:
        return rgb
    yy, xx = np.indices((h, w))
    xy = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    xy = minmax_normalize(xy)
    return np.column_stack([rgb, xy])


def superpixel_features(image_rgb: np.ndarray, n_segments: int) -> tuple[np.ndarray, np.ndarray]:
    image_float = image_rgb.astype(np.float32) / 255.0
    segments = slic(image_float, n_segments=n_segments, compactness=10, sigma=1, start_label=0)
    gray = rgb2gray(image_float)
    real, imag = gabor(gray, frequency=0.25)
    magnitude = np.sqrt(real**2 + imag**2)
    features: list[np.ndarray] = []
    for segment_id in range(int(segments.max()) + 1):
        mask = segments == segment_id
        pixels = image_float[mask]
        mean_rgb = pixels.mean(axis=0)
        histograms = []
        for channel in range(3):
            hist, _ = np.histogram(pixels[:, channel], bins=16, range=(0.0, 1.0), density=True)
            histograms.append(hist)
        texture = np.array([magnitude[mask].mean(), magnitude[mask].std()])
        features.append(np.concatenate([mean_rgb, *histograms, texture]))
    return minmax_normalize(np.vstack(features)), segments


def colorize_labels(labels: np.ndarray, shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    num_labels = int(labels.max()) + 1
    palette = rng.integers(32, 256, size=(num_labels, 3), dtype=np.uint8)
    return palette[labels].reshape(shape[0], shape[1], 3)


def segment_image(image_bgr: np.ndarray, mode: str, clusters: int, superpixels: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    if mode == "superpixel":
        features, segments = superpixel_features(image_rgb, superpixels)
        labels, _ = kmeans(features, clusters, seed=seed)
        segment_labels = labels[segments]
        clustered = colorize_labels(segment_labels.reshape(-1), (h, w), seed)
        boundary = (mark_boundaries(image_rgb, segments) * 255).astype(np.uint8)
        return clustered, boundary
    include_spatial = mode == "pixel-rgbxy"
    features = pixel_features(image_rgb, include_spatial)
    labels, _ = kmeans(features, clusters, seed=seed)
    return colorize_labels(labels, (h, w), seed), None


def save_comparison(image_bgr: np.ndarray, clustered_rgb: np.ndarray, boundary_rgb: np.ndarray | None, output: Path) -> None:
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    panels = [original_rgb, clustered_rgb]
    if boundary_rgb is not None:
        panels.append(boundary_rgb)
    panel = np.hstack(panels)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsupervised image segmentation")
    parser.add_argument("--input", type=Path, required=True, help="Directory of input images")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=["superpixel", "pixel-rgb", "pixel-rgbxy"], default="superpixel")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--superpixels", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images found in {args.input}")
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skipping unreadable image: {path}")
            continue
        clustered, boundary = segment_image(image, args.mode, args.clusters, args.superpixels, args.seed)
        destination = args.output / f"{path.stem}_{args.mode}.jpg"
        save_comparison(image, clustered, boundary, destination)
        print(f"Saved {destination}")


if __name__ == "__main__":
    main()
