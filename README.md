# Unsupervised Image Segmentation

Unsupervised image segmentation using **custom K-Means**, SLIC superpixels, color statistics, spatial information, histograms, and Gabor texture responses.

## Highlights

- K-Means implemented directly with NumPy
- Pixel-level RGB and RGB+XY feature spaces
- SLIC superpixel generation
- Superpixel mean-color features
- Per-channel color histograms
- Gabor texture features
- Feature normalization
- Reproducible clustering seed
- Batch CLI that saves visual comparison panels

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Segment all images in a directory:

```bash
python src/segment.py --input data/images --output outputs --clusters 5 --superpixels 500
```

Switch to pixel-level RGB+spatial features:

```bash
python src/segment.py --input data/images --output outputs --mode pixel-rgbxy --clusters 5
```

## Modes

- `superpixel`: SLIC regions represented by color histograms, mean RGB, and Gabor texture responses.
- `pixel-rgb`: K-Means over normalized RGB values.
- `pixel-rgbxy`: K-Means over normalized RGB values plus normalized pixel coordinates.

The dataset is intentionally excluded from version control.
