# Unsupervised Image Segmentation

Explore three ways to turn an image into regions without labels. The core is a custom NumPy K-means implementation, paired with color, spatial, or texture features.

![Coffee and cat photographs compared across RGB, RGB plus position, and SLIC plus texture segmentation](examples/mode-comparison.jpg)

Both rows use five clusters and the same seed across modes. RGB alone can join distant pixels of similar color. Adding position makes cluster assignments spatially sensitive. The superpixel mode groups adjacent pixels before comparing regional color and texture features. Cluster colors are identifiers for each run.

## Quick start

Requires Python 3.10+. Run these commands in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python src/segment.py --input examples/images --output outputs/demo --mode superpixel --clusters 5
```

Use a directory of JPG, PNG, BMP, or TIFF images for your own input. The CLI saves one comparison JPEG per readable image. Use `--max-side 1200` to downscale large images while preserving their aspect ratio.

| Mode | Features |
| --- | --- |
| `pixel-rgb` | Normalized RGB per pixel |
| `pixel-rgbxy` | Normalized RGB plus x/y coordinates |
| `superpixel` | Per-region mean RGB, color histograms and Gabor response statistics |

```bash
python src/segment.py --input examples/images --output outputs/demo --mode pixel-rgbxy --clusters 5
```

The custom K-means code assigns samples in batches to bound the size of its distance matrix. A fixed seed controls initial centers and display colors. SLIC can return fewer regions than requested, so lower `--clusters` if an image has too few superpixels. Regions are grouped by feature similarity and a cluster can cover several disconnected parts of an image.

## Reuse the label map

```bash
python src/segment.py --input examples/images --output outputs/labels --mode superpixel --clusters 5 --save-labels
```

`--save-labels` adds an `int32` NumPy array beside each JPEG. Its shape is the processed image's height and width, including any resizing from `--max-side`. The entries are zero-based cluster IDs.

## CPU and memory comparison

```bash
for mode in pixel-rgb pixel-rgbxy superpixel; do
  python benchmark.py --mode "$mode"
done
```

Each [Linux run](examples/segmentation-benchmark.json) processes the same two images at a 360 px maximum side. Wall time includes loading, segmentation, and JPEG output. Peak RSS measures the full process.

| Mode | Wall time (s) | Peak RSS (MiB) |
| --- | ---: | ---: |
| RGB | 0.85 | 110.7 |
| RGB + position | 0.79 | 116.2 |
| SLIC + texture | 1.16 | 112.1 |

## Verify

```bash
python -m unittest discover -s tests
```

## Credits

The coffee photograph is by Rachel Michetti, courtesy of Pikolo Espresso Bar. The Chelsea photograph is by Stefan van der Walt. Both are distributed under CC0 through [scikit-image's sample data](https://scikit-image.org/docs/stable/api/skimage.data.html). See [LICENSE](LICENSE) for the source code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
