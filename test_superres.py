import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import model_backend as backend


class SuperresTests(unittest.TestCase):
    def test_model_receives_bgr_and_result_returns_rgb(self):
        source = Image.new('RGB', (8, 8), (250, 70, 12))
        class Model:
            def enhance(inner, pixels, outscale):
                self.assertEqual(pixels[0, 0].tolist(), [12, 70, 250])
                self.assertTrue(pixels.flags.c_contiguous)
                result = np.zeros_like(pixels)
                result[:] = [5, 60, 200]
                return result, 'RGB'
        with patch.object(backend, 'create_realesrgan_upsampler', return_value=Model()):
            result = backend.super_resolve_realesrgan(source, 1)
        self.assertEqual(result.getpixel((0, 0)), (200, 60, 5))

    def test_one_x_runs_model_and_zero_face_strength_skips_face_model(self):
        source = Image.new('RGB', (8, 8), 'red')
        with patch.object(backend, 'super_resolve_realesrgan', return_value=source) as sr, \
             patch.object(backend, 'super_resolve_codeformer') as face:
            result, engine = backend.super_resolve(source, scale=1, face_strength=0, face_model='codeformer')
        sr.assert_called_once()
        face.assert_not_called()
        self.assertIn('Real-ESRGAN', engine)
        self.assertEqual(result.size, source.size)

    def test_zero_processing_controls_leave_model_pixels_unchanged(self):
        rng = np.random.default_rng(4)
        source = Image.fromarray(rng.integers(0, 256, (64, 64, 3), np.uint8))
        output = backend.postprocess_restored_image(source, Image.new('RGB', source.size), 1, 0, 0)
        np.testing.assert_array_equal(np.asarray(output), np.asarray(source))

    def test_zero_model_strength_is_exact_resize_without_inference(self):
        source = Image.new('RGB', (11, 13), 'red')
        with patch.object(backend, 'super_resolve_realesrgan') as sr:
            result, engine = backend.super_resolve(source, scale=2, restore_strength=0)
        sr.assert_not_called()
        self.assertEqual(result.size, (22, 26))
        np.testing.assert_array_equal(np.asarray(result), np.asarray(source.resize((22, 26), Image.Resampling.LANCZOS)))

    def test_model_failure_does_not_return_fake_enhancement(self):
        with patch.object(backend, 'super_resolve_realesrgan', side_effect=RuntimeError('model unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'model unavailable'):
                backend.super_resolve(Image.new('RGB', (32, 32)))

    def test_selected_face_model_failure_does_not_switch_to_another_face_model(self):
        source = Image.new('RGB', (8, 8))
        with patch.object(backend, 'super_resolve_codeformer', side_effect=RuntimeError('no face')), \
             patch.object(backend, 'super_resolve_gfpgan') as other, \
             patch.object(backend, 'super_resolve_realesrgan', return_value=source):
            result, engine = backend.super_resolve(source, face_model='codeformer')
        other.assert_not_called()
        self.assertNotIn('CodeFormer', engine)

    def test_swinir_selection_does_not_run_realesrgan(self):
        source = Image.new('RGB', (8, 8), 'red')
        with patch.object(backend.superres_swinir, 'restore', return_value=source) as restore, \
             patch.object(backend, 'super_resolve_realesrgan') as gan:
            output, engine = backend.super_resolve(source, scale=1, sharpness=0, sr_model='swinir')
        restore.assert_called_once()
        gan.assert_not_called()
        self.assertEqual(output.tobytes(), source.tobytes())
        self.assertIn('SwinIR', engine)

    def test_swinir_rejects_incompatible_options(self):
        source = Image.new('RGB', (8, 8))
        with self.assertRaisesRegex(ValueError, 'Real-ESRGAN'):
            backend.super_resolve(source, scale=4, sr_model='swinir')
        with self.assertRaisesRegex(ValueError, '人脸'):
            backend.super_resolve(source, sr_model='swinir', face_model='codeformer')

    @unittest.skipUnless(backend.module_available('torch'), 'PyTorch is not installed')
    def test_swinir_tiles_cover_odd_and_thin_inputs_without_color_changes(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, pixels):
                self_outer.assertTrue(all(length % 8 == 0 for length in pixels.shape[-2:]))
                return pixels.repeat_interleave(2, -2).repeat_interleave(2, -1)

        self_outer = self
        model = Model()
        rng = np.random.default_rng(8)
        for h, w in [(25, 37), (1, 25)]:
            with self.subTest(size=(w, h)):
                pixels = rng.integers(0, 256, (h, w, 3), np.uint8)
                output = backend.superres_swinir.restore(Image.fromarray(pixels), 2, model, tile=16, overlap=8)
                np.testing.assert_array_equal(np.asarray(output), pixels.repeat(2, 0).repeat(2, 1))


if __name__ == '__main__': unittest.main()
