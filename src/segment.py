from __future__ import annotations

import argparse
import sys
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


def assign_clusters(data: np.ndarray, centroids: np.ndarray, sample_norms: np.ndarray) -> np.ndarray:
    labels = np.empty(len(data), dtype=np.intp)
    center_norms = np.einsum("ij,ij->i", centroids, centroids)
    batch_size = max(1, min(32_768, 1_000_000 // len(centroids)))
    for start in range(0, len(data), batch_size):
        stop = start + batch_size
        # Squared Euclidean distances without allocating samples × clusters × features.
        distances = data[start:stop] @ centroids.T
        distances *= -2
        distances += sample_norms[start:stop, None]
        distances += center_norms
        labels[start:stop] = np.argmin(distances, axis=1)
    return labels


def kmeans(data: np.ndarray, k: int, tolerance: float = 1e-4, max_iterations: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or not data.shape[1] or not np.isfinite(data).all():
        raise ValueError("K-means requires a finite samples-by-features matrix")
    if k <= 0 or k > len(data):
        raise ValueError(f"Cluster count must be between 1 and the number of samples ({len(data)})")
    if max_iterations < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Maximum iterations and tolerance must be positive")
    rng = np.random.default_rng(seed)
    centroids = data[rng.choice(len(data), size=k, replace=False)].copy()
    sample_norms = np.einsum("ij,ij->i", data, data)
    for _ in range(max_iterations):
        labels = assign_clusters(data, centroids, sample_norms)
        counts = np.bincount(labels, minlength=k)
        nonempty = counts > 0
        new_centroids = centroids.copy()
        for feature, values in enumerate(data.T):
            sums = np.bincount(labels, weights=values, minlength=k)
            new_centroids[nonempty, feature] = sums[nonempty] / counts[nonempty]
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tolerance:
            break
    return assign_clusters(data, centroids, sample_norms), centroids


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
    if n_segments <= 0:
        raise ValueError("Superpixel count must be positive")
    image_float = image_rgb.astype(np.float32) / 255.0
    segments = slic(image_float, n_segments=n_segments, compactness=10, sigma=1, start_label=0)
    _, segment_indices = np.unique(segments, return_inverse=True)
    segments = segment_indices.reshape(segments.shape)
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
            hist, _ = np.histogram(pixels[:, channel], bins=16, range=(0.0, 1.0))
            histograms.append(hist / len(pixels))
        texture = np.array([magnitude[mask].mean(), magnitude[mask].std()])
        features.append(np.concatenate([mean_rgb, *histograms, texture]))
    return minmax_normalize(np.vstack(features)), segments


def colorize_labels(labels: np.ndarray, shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    num_labels = int(labels.max()) + 1
    palette = rng.integers(32, 256, size=(num_labels, 3), dtype=np.uint8)
    return palette[labels].reshape(shape[0], shape[1], 3)


def segment_and_render(
    image_bgr: np.ndarray, mode: str, clusters: int, superpixels: int, seed: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    if mode not in {"superpixel", "pixel-rgb", "pixel-rgbxy"}:
        raise ValueError(f"Unknown segmentation mode: {mode}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    if mode == "superpixel":
        features, segments = superpixel_features(image_rgb, superpixels)
        labels, _ = kmeans(features, clusters, seed=seed)
        labels = labels[segments]
        boundary = (mark_boundaries(image_rgb, segments) * 255).astype(np.uint8)
    else:
        features = pixel_features(image_rgb, include_spatial=mode == "pixel-rgbxy")
        labels, _ = kmeans(features, clusters, seed=seed)
        boundary = None
    return colorize_labels(labels.reshape(-1), (h, w), seed), boundary, labels.reshape(h, w)


def segment_image(image_bgr: np.ndarray, mode: str, clusters: int, superpixels: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    clustered, boundary, _ = segment_and_render(image_bgr, mode, clusters, superpixels, seed)
    return clustered, boundary


def save_comparison(image_bgr: np.ndarray, clustered_rgb: np.ndarray, boundary_rgb: np.ndarray | None, output: Path) -> None:
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    panels = [original_rgb, clustered_rgb]
    if boundary_rgb is not None:
        panels.append(boundary_rgb)
    panel = np.hstack(panels)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised image segmentation")
    parser.add_argument("--input", type=Path, required=True, help="Directory of input images")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=["superpixel", "pixel-rgb", "pixel-rgbxy"], default="superpixel")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--superpixels", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, help="Downscale images with a longer side above this size")
    parser.add_argument("--save-labels", action="store_true", help="Save a per-pixel integer cluster ID array beside each JPEG")
    args = parser.parse_args()
    if args.max_side is not None and args.max_side < 1:
        parser.error("--max-side must be positive")
    try:
        paths = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise ValueError(f"No images found in {args.input}")
        keep_extensions = len({path.stem for path in paths}) != len(paths)
        written = 0
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"Skipping unreadable image: {path}", file=sys.stderr)
                continue
            longest_side = max(image.shape[:2])
            if args.max_side is not None and longest_side > args.max_side:
                scale = args.max_side / longest_side
                size = tuple(max(1, round(side * scale)) for side in image.shape[1::-1])
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            clustered, boundary, labels = segment_and_render(image, args.mode, args.clusters, args.superpixels, args.seed)
            name = path.name if keep_extensions else path.stem
            destination = args.output / f"{name}_{args.mode}.jpg"
            save_comparison(image, clustered, boundary, destination)
            if args.save_labels:
                np.save(destination.with_name(f"{destination.stem}_labels.npy"), labels.astype(np.int32), allow_pickle=False)
            written += 1
            print(f"Saved {destination}")
        if not written:
            raise ValueError(f"No readable images found in {args.input}")
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
