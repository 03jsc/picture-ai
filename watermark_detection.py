"""Conservative candidates for a repeated, axis-aligned watermark lattice."""

import cv2
import numpy as np
from PIL import Image, ImageOps


def _period(signal, minimum=40):
    limit = len(signal) // 2
    peaks = [i for i in range(minimum, limit)
             if signal[i] == np.max(signal[max(0, i - 8):i + 9])]
    peaks.sort(key=lambda i: float(signal[i]), reverse=True)
    if not peaks or signal[peaks[0]] < 0.035:
        return None
    best = peaks[0]
    # A broad edge or several unrelated peaks do not establish a repeat.
    rivals = [i for i in peaks[1:] if abs(i - best) > 20 and abs(i * 2 - best) > 12]
    if rivals and signal[best] < 1.65 * max(0.01, signal[rivals[0]]):
        return None
    return best


def detect_watermark_mask(image: Image.Image, margin: int = 5, preserve_text: bool = True) -> tuple[Image.Image, dict]:
    source = ImageOps.exif_transpose(image).convert('RGB')
    empty = Image.new('L', source.size)
    missing = {'regions': 0, 'coverage': 0, 'method': 'repeated-pattern',
               'message': '未找到可靠的重复水印，请用笔刷标记；已处理过的图片建议重新上传原图。'}
    ratio = min(1.0, 1600 / max(source.size))
    work = source.resize((max(1, round(source.width * ratio)),
                          max(1, round(source.height * ratio))))
    rgb = np.asarray(work, np.float32)
    h, w = rgb.shape[:2]
    if min(h, w) < 120:
        return empty, missing
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    high = np.clip(gray - cv2.GaussianBlur(gray, (0, 0), 3), -20, 20)
    energy = float(np.mean(high ** 2))
    if energy < 1:
        return empty, missing
    spectrum = np.fft.rfft2(high, s=(h * 2, w * 2))
    correlation = np.fft.irfft2(spectrum * spectrum.conj(), s=(h * 2, w * 2)).real[:h, :w]
    correlation /= (h - np.arange(h))[:, None] * (w - np.arange(w))[None, :]
    correlation /= energy
    dx, dy = _period(correlation[0]), _period(correlation[:, 0])
    if dx is None or dy is None:
        return empty, missing

    kernel_size = max(9, min(41, round(min(dx, dy) * .13))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dark = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, kernel) - rgb
    light = rgb - cv2.morphologyEx(rgb, cv2.MORPH_OPEN, kernel)
    origins = [(x, y) for y in range(0, h, dy) for x in range(0, w, dx)]
    if len(origins) > 80:
        origins = [origins[i] for i in np.linspace(0, len(origins) - 1, 80).astype(int)]

    def fold(values):
        tiles = []
        for x, y in origins:
            tile = np.full((dy, dx, 3), np.nan, np.float32)
            crop = values[y:y + dy, x:x + dx]
            tile[:crop.shape[0], :crop.shape[1]] = crop
            tiles.append(tile)
        return np.asarray(tiles)

    dark_tiles, light_tiles = fold(dark), fold(light)
    dark_template = np.nanmedian(dark_tiles, axis=0)
    light_template = np.nanmedian(light_tiles, axis=0)
    # Use the dominant polarity, so the halos around strokes are not selected too.
    if np.percentile(light_template, 98) > np.percentile(dark_template, 98):
        tiles, template = light_tiles, light_template
    else:
        tiles, template = dark_tiles, dark_template
    magnitude = np.max(template, axis=2)
    votes = (np.sum(tiles * template, axis=3) > magnitude[None] ** 2 * .3).sum(axis=0)
    available = np.isfinite(tiles[:, :, :, 0]).sum(axis=0)
    selected = (magnitude > 13) & (votes >= np.maximum(3, available * .6))
    tile_mask = selected.astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(tile_mask)
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        if area < 6 or cw > dx * .8 or ch > dy * .8:
            tile_mask[labels == label] = 0
    if not np.any(tile_mask) or np.mean(tile_mask > 0) > .2:
        return empty, missing
    # Include antialiasing/compression fringes; the returned preview includes this margin.
    tile_mask = cv2.morphologyEx(tile_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Stroke continuity must not change when the user expands removal padding.
    protection_context = np.tile(
        cv2.dilate(tile_mask, np.ones((11, 11), np.uint8)),
        (h // dy + 1, w // dx + 1),
    )[:h, :w]
    margin = max(0, min(8, int(margin)))
    tile_mask = cv2.dilate(tile_mask, np.ones((margin * 2 + 1, margin * 2 + 1), np.uint8))
    mask = np.tile(tile_mask, (h // dy + 1, w // dx + 1))[:h, :w].copy()
    expected = np.tile(np.mean(template, axis=2), (h // dy + 1, w // dx + 1))[:h, :w]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((9, 9), np.uint8)))
    regions = 0
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        region = labels[y:y + ch, x:x + cw] == label
        observed = high[y:y + ch, x:x + cw][region]
        reference = expected[y:y + ch, x:x + cw][region]
        score = 0
        if observed.std() > .5 and reference.std() > .5:
            score = abs(float(np.corrcoef(observed, reference)[0, 1]))
        # Verify each occurrence, including the partial ones at the image edges.
        if score < .18 or area < 12:
            mask[y:y + ch, x:x + cw][region] = 0
        else:
            regions += 1
    if regions < 3:
        return empty, missing
    protected = np.zeros((h, w), np.uint8)
    if preserve_text:
        # Dark strokes stronger than the repeated template are scene content candidates.
        # Protect them BEFORE inference, so LaMa also sees the retained strokes as context.
        repeated_dark = np.tile(dark_template, (h // dy + 1, w // dx + 1, 1))[:h, :w]
        excess = np.min(dark - repeated_dark, axis=2)
        backdrop = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        strokes = ((excess > 30) & (backdrop > 110)).astype(np.uint8)
        n, components, properties, _ = cv2.connectedComponentsWithStats(strokes)
        for label in range(1, n):
            component = components == label
            # Require continuity with visible content outside the watermark.
            if properties[label, cv2.CC_STAT_AREA] >= 8 and np.count_nonzero(component & (protection_context == 0)) >= 6:
                protected[component] = 255
        protected = cv2.dilate(protected, np.ones((3, 3), np.uint8))
        protected[mask == 0] = 0
        mask[protected > 0] = 0
    result = Image.fromarray(mask).resize(source.size, Image.Resampling.NEAREST)
    protection = Image.fromarray(protected).resize(source.size, Image.Resampling.NEAREST)
    protected_pixels = int(np.count_nonzero(np.asarray(protection)))
    coverage = round(float(np.mean(np.asarray(result) > 0)) * 100, 2)
    return result, {'regions': regions, 'coverage': coverage, 'method': 'repeated-pattern',
                    'period': [int(dx), int(dy)], 'workSize': list(work.size),
                    'protectedPixels': protected_pixels,
                    'message': f'已标记 {regions} 处候选水印，覆盖 {coverage}% 图片；保留 {protected_pixels} 个深色笔画像素。'}
