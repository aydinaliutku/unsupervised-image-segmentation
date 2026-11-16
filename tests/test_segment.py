import unittest

import numpy as np

from src.segment import assign_clusters, kmeans, segment_image


class SegmentationTests(unittest.TestCase):
    def test_batched_assignment_matches_direct_distances(self):
        rng = np.random.default_rng(42)
        data = rng.random((40_000, 5))
        centers = rng.random((4, 5))
        direct = np.linalg.norm(data[:, None] - centers, axis=2).argmin(axis=1)
        actual = assign_clusters(data, centers, np.einsum("ij,ij->i", data, data))
        np.testing.assert_array_equal(actual, direct)

    def test_integer_inputs_produce_fractional_centroids(self):
        labels, centers = kmeans(np.array([[1], [2]], dtype=np.uint8), k=1)
        np.testing.assert_array_equal(labels, [0, 0])
        np.testing.assert_allclose(centers, [[1.5]])

    def test_constant_color_is_a_valid_normalized_input(self):
        image = np.full((12, 10, 3), 100, dtype=np.uint8)
        clustered, boundary = segment_image(image, "pixel-rgb", 2, 4, 42)
        self.assertEqual(clustered.shape, image.shape)
        self.assertIsNone(boundary)
        self.assertEqual(len(np.unique(clustered.reshape(-1, 3), axis=0)), 1)
