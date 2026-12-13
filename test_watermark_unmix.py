import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from watermark_unmix import fit_layer, unmix_watermark, suppress_halo
from watermark_detection import detect_watermark_mask


class LayerTests(unittest.TestCase):
    def test_halo_cleanup_preserves_core_and_reduces_bright_ring(self):
        repaired = np.full((64, 64, 3), 160, np.uint8)
        corrected = repaired.copy()
        corrected[22:42, 26:38] = 215
        corrected[25:39, 29:35] = 40
        strokes = np.zeros((64, 64), bool)
        strokes[24:40, 28:36] = True
        requested = np.zeros((64, 64), bool)
        requested[20:44, 24:40] = True
        output = suppress_halo(corrected, repaired, strokes, requested)
        np.testing.assert_array_equal(output[25:39, 29:35], corrected[25:39, 29:35])
        np.testing.assert_array_equal(output[~requested], corrected[~requested])
        self.assertLess(float(output[22:24, 26:38].mean()), float(corrected[22:24, 26:38].mean()))
        np.testing.assert_array_equal(suppress_halo(corrected, repaired, strokes, requested, 0), corrected)

    def test_isolated_thin_stroke_is_not_erased(self):
        repaired = np.full((40, 40, 3), 180, np.uint8)
        corrected = repaired.copy()
        corrected[12:28, 20] = 55
        strokes = np.zeros((40, 40), bool)
        strokes[12:28, 20] = True
        result = suppress_halo(corrected, repaired, strokes, np.ones((40, 40), bool))
        np.testing.assert_array_equal(result[strokes], corrected[strokes])

    def test_known_translucent_layer_is_recovered(self):
        rng = np.random.default_rng(3)
        background = rng.uniform(20, 240, (15, 8, 9, 3)).astype(np.float32)
        observed = .72 * background + np.array([55, 25, 8], np.float32)
        transmission, color = fit_layer(observed, background, np.ones_like(observed, bool))
        np.testing.assert_allclose(transmission, .72, atol=.0001)
        recovered = (observed - color) / transmission[None, :, :, None]
        np.testing.assert_allclose(recovered, background, atol=.001)

    def test_unknown_layer_does_not_invent_corrections(self):
        bg = np.full((5, 4, 4, 3), 150, np.float32)
        transmission, color = fit_layer(bg - 20, bg, np.ones_like(bg, bool))
        self.assertTrue(np.all(transmission == 1))
        self.assertTrue(np.all(color == 0))

    def test_missing_pattern_is_actionable_error(self):
        with self.assertRaises(ValueError):
            unmix_watermark(Image.new('RGB', (200, 200), 'white'), Image.new('L', (200, 200), 255), None)

    def test_unselected_pixels_and_manual_exclusions_are_unchanged(self):
        path = Path(__file__).parent / 'private_samples' / 'classroom.jpg'
        if not path.is_file():
            self.skipTest('Local classroom fixture is not installed')
        with Image.open(path) as sample:
            source = sample.convert('RGB')
        mask, _ = detect_watermark_mask(source, preserve_text=False)
        mask.paste(0, (600, 160, 760, 230))
        result = unmix_watermark(source, mask, lambda image, selection: Image.new('RGB', image.size, 'red'))
        outside = np.asarray(mask) == 0
        np.testing.assert_array_equal(np.asarray(source)[outside], np.asarray(result)[outside])


if __name__ == '__main__': unittest.main()
