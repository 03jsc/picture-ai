from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


WEIGHT = Path(__file__).parent / 'models' / '001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth'
MAX_INPUT_PIXELS = 8_000_000


@lru_cache(maxsize=1)
def load_model():
    import torch
    from model_backend import patch_torchvision_functional_tensor

    if not WEIGHT.is_file():
        raise RuntimeError('SwinIR x2 权重未安装')
    patch_torchvision_functional_tensor()
    from basicsr.archs.swinir_arch import SwinIR

    model = SwinIR(
        upscale=2, in_chans=3, img_size=64, window_size=8, img_range=1.,
        depths=[6] * 6, embed_dim=180, num_heads=[6] * 6, mlp_ratio=2,
        upsampler='pixelshuffle', resi_connection='1conv',
    )
    checkpoint = torch.load(WEIGHT, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['params'], strict=True)
    return model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')


def restore(image, scale, model=None, tile=192, overlap=32):
    if not 1 <= scale <= 2:
        raise ValueError('SwinIR 保真模式支持 1x、1.3x、2x；4x 请选择 Real-ESRGAN')
    if tile < 8 or tile % 8 or overlap < 0 or overlap >= tile or overlap % 8:
        raise ValueError('Invalid SwinIR tile dimensions')
    if image.width * image.height > MAX_INPUT_PIXELS:
        raise ValueError('SwinIR 保真模式支持最多 800 万像素；更大的图片请选择 Real-ESRGAN')

    import torch

    model = load_model() if model is None else model
    device = next(model.parameters()).device
    source = ImageOps.exif_transpose(image).convert('RGB')
    pixels = np.asarray(source, dtype=np.float32) / 255
    h, w = pixels.shape[:2]
    pixels = np.pad(pixels, ((0, (-h) % 8), (0, (-w) % 8), (0, 0)), mode='symmetric')
    height, width = pixels.shape[:2]
    result = np.zeros((height * 2, width * 2, 3), dtype=np.float32)
    weights = np.zeros((height * 2, width * 2, 1), dtype=np.float32)
    th, tw = min(tile, height), min(tile, width)
    ys = list(range(0, height - th, tile - overlap)) + [height - th]
    xs = list(range(0, width - tw, tile - overlap)) + [width - tw]
    # Average overlapping predictions, keeping the full-size accumulator off GPU.
    with torch.inference_mode():
        for y in ys:
            for x in xs:
                patch = np.ascontiguousarray(pixels[y:y + th, x:x + tw].transpose(2, 0, 1))
                prediction = model(torch.from_numpy(patch).unsqueeze(0).to(device))
                prediction = prediction[0].float().cpu().numpy().transpose(1, 2, 0)
                region = np.s_[y * 2:(y + th) * 2, x * 2:(x + tw) * 2]
                result[region] += prediction
                weights[region] += 1
    result = result[:h * 2, :w * 2]
    result /= weights[:h * 2, :w * 2]
    np.clip(result, 0, 1, out=result)
    result *= 255
    np.rint(result, out=result)
    output = Image.fromarray(result.astype(np.uint8))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return output if output.size == size else output.resize(size, Image.Resampling.LANCZOS)
