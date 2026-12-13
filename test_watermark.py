import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import model_backend as backend
from watermark_detection import detect_watermark_mask


class MaskContractTests(unittest.TestCase):
    def test_transparent_rgb_is_not_a_selection(self):
        mask = Image.new('RGBA', (80, 60), (255, 255, 255, 0))
        self.assertFalse(backend.mask_has_content(backend.normalize_mask(mask, mask.size)))

    def test_colored_brush_uses_alpha_and_opaque_masks_use_luminance(self):
        mask = np.zeros((60, 80, 4), np.uint8)
        mask[20:30, 30:40] = (39, 93, 208, 132)
        selected = np.asarray(backend.normalize_mask(Image.fromarray(mask), (80, 60)))
        self.assertEqual(np.count_nonzero(selected), 100)
        rgb = np.zeros((60, 80, 3), np.uint8)
        rgb[20:30, 30:40] = 255
        self.assertTrue(np.array_equal(selected, backend.normalize_mask(Image.fromarray(rgb), (80, 60))))

    def test_selection_cannot_silently_change_dimensions(self):
        with self.assertRaises(ValueError):
            backend.normalize_mask(Image.new('L', (40, 40)), (80, 80))

    def test_fast_repair_keeps_every_unselected_pixel(self):
        rng = np.random.default_rng(2)
        source = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[25:35, 25:35] = 255
        out = backend.inpaint_classic(Image.fromarray(source), Image.fromarray(mask))
        np.testing.assert_array_equal(np.asarray(out)[mask == 0], source[mask == 0])

    def test_sd_cannot_feather_into_unselected_pixels(self):
        source = Image.new('RGB', (96, 80), (5, 100, 180))
        mask = Image.new('L', source.size)
        mask.paste(255, (40, 30, 48, 40))
        class FakePipeline:
            def __call__(self, **kwargs):
                return type('Result', (), {'images': [Image.new('RGB', kwargs['image'].size, 'red')]})()
        with patch.object(backend, 'get_sd_model_source', return_value='mock'), \
             patch.object(backend, 'load_sd_inpaint_pipeline', return_value=FakePipeline()):
            out = backend.inpaint_sd15(source, mask, '', '', .5, 8, 3)
        outside = np.asarray(mask) == 0
        np.testing.assert_array_equal(np.asarray(out)[outside], np.asarray(source)[outside])

    @unittest.skipUnless(backend.module_available('torch'), 'PyTorch is not installed')
    def test_lama_tiles_preserve_size_color_and_unselected_pixels(self):
        import torch

        source = Image.new('RGB', (1101, 633), (7, 101, 201))
        mask = Image.new('L', source.size)
        mask.paste(255, (500, 500, 530, 530))
        mask.paste(255, (1090, 622, 1101, 633))
        calls = []
        def fake(image, selection):
            calls.append(image.shape)
            self.assertEqual(image.shape[-1] % 8, 0)
            self.assertEqual(image.shape[-2] % 8, 0)
            result = torch.zeros_like(image)
            result[:, 0] = 1
            return result
        with patch.object(backend, 'load_lama_model', return_value=(fake, 'cpu')):
            out = np.asarray(backend.inpaint_lama(source, mask))
        selected = np.asarray(mask) > 0
        np.testing.assert_array_equal(out[~selected], np.asarray(source)[~selected])
        self.assertTrue(np.all(out[selected] == [255, 0, 0]))
        self.assertGreater(len(calls), 1)

    def test_unknown_engine_and_fully_selected_image_are_rejected(self):
        source = Image.new('RGB', (32, 32))
        mask = Image.new('L', source.size, 255)
        for method in ('unknown', 'lama', 'sd15', 'local'):
            with self.assertRaises(ValueError):
                backend.inpaint_image(source, mask, method=method)


class DetectionTests(unittest.TestCase):
    def load_classroom_sample(self):
        path = Path(__file__).parent / 'private_samples' / 'classroom.jpg'
        if not path.is_file():
            self.skipTest('Local classroom fixture is not installed')
        with Image.open(path) as sample:
            return sample.convert('RGB')

    def test_protection_retains_connected_ink_without_preserving_plain_logo(self):
        source = self.load_classroom_sample()
        protected_mask, info = detect_watermark_mask(source, margin=5, preserve_text=True)
        full_mask, _ = detect_watermark_mask(source, margin=5, preserve_text=False)
        protected = (np.asarray(full_mask) > 0) & (np.asarray(protected_mask) == 0)
        self.assertEqual(int(protected.sum()), info['protectedPixels'])
        self.assertTrue(protected[160:230, 610:760].any())
        self.assertFalse(protected[445:480, 620:665].any())
        self.assertFalse(np.any((np.asarray(protected_mask) > 0) & (np.asarray(full_mask) == 0)))
        expanded, _ = detect_watermark_mask(source, margin=7, preserve_text=True)
        self.assertFalse(np.any((np.asarray(expanded) > 0) & protected))

    def test_blank_and_noise_are_not_fabricated_watermarks(self):
        rng = np.random.default_rng(1)
        images = [Image.new('RGB', (640, 480), (120, 150, 180)),
                  Image.fromarray(rng.integers(0, 256, (480, 640, 3), np.uint8))]
        for image in images:
            mask, details = detect_watermark_mask(image)
            self.assertIsNone(mask.getbbox())
            self.assertEqual(details['regions'], 0)

    def test_classroom_regression_when_sample_is_available(self):
        source = self.load_classroom_sample()
        mask, details = detect_watermark_mask(source)
        selected = np.asarray(mask) > 0
        self.assertEqual(mask.size, source.size)
        self.assertGreater(details['regions'], 8)
        self.assertGreater(details['coverage'], 4)
        self.assertLess(details['coverage'], 12)
        self.assertTrue(selected[350:440, 680:830].any())
        self.assertTrue(selected[440:480, 620:660].any())
        self.assertFalse(selected[285:390, 520:650].any())
        self.assertFalse(selected[:80, 50:1300].any())


if __name__ == '__main__':
    unittest.main()
