import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class SegmentationWorkflowTests(unittest.TestCase):
    def test_all_modes_save_resized_comparison_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            for mode in ("superpixel", "pixel-rgb", "pixel-rgbxy"):
                with self.subTest(mode=mode):
                    result = subprocess.run(
                        [
                            sys.executable, "src/segment.py", "--input", "examples/images",
                            "--output", temporary, "--mode", mode, "--clusters", "3",
                            "--superpixels", "50", "--max-side", "120",
                            "--save-labels",
                        ],
                        cwd=ROOT, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    image = cv2.imread(str(Path(temporary) / f"coffee_{mode}.jpg"))
                    self.assertIsNotNone(image)
                    panels = 3 if mode == "superpixel" else 2
                    self.assertEqual(image.shape[:2], (80, 120 * panels))
                    labels = np.load(Path(temporary) / f"coffee_{mode}_labels.npy", allow_pickle=False)
                    self.assertEqual(labels.shape, (80, 120))
                    self.assertEqual(labels.dtype, np.int32)
                    self.assertTrue(np.all((labels >= 0) & (labels < 3)))
