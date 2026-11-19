# Unsupervised Image Segmentation

Explore three ways to turn an image into regions without labels. The core is a custom NumPy K-means implementation, paired with color, spatial, or texture features.

![Coffee photograph, five clustered regions, and SLIC boundaries](examples/coffee_superpixel.jpg)

The panels show the input, cluster map, and SLIC superpixel boundaries from left to right. The colors identify clusters within this image.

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

```bash
python -m unittest discover -s tests
```

## Credits

The example photograph is by Rachel Michetti, courtesy of Pikolo Espresso Bar, released under CC0 and distributed through [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee). See [LICENSE](LICENSE) for the source code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
