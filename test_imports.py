import unittest

from core import (
    RandomRegressionDataset,
    RandomImageDataset,
)

class TestImports(unittest.TestCase):
    def test_regression_import(self):
        ds = RandomRegressionDataset(num_samples=2, input_size=4, output_size=1, seed=0)
        x, y = ds[0]
        self.assertEqual(tuple(x.shape), (4,))
        self.assertEqual(tuple(y.shape), (1,))

    def test_image_import(self):
        ds = RandomImageDataset(num_samples=2, image_size=8, num_classes=3, seed=0)
        image, label = ds[0]
        self.assertEqual(tuple(image.shape), (1, 8, 8))
        self.assertIsInstance(int(label), int)


if __name__ == "__main__":
    unittest.main()