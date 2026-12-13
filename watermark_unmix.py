"""Estimate a repeated translucent layer; never generate handwriting in the stroke zone."""
import cv2
import numpy as np
from PIL import Image

from watermark_detection import detect_watermark_mask


def fit_layer(observed, background, valid):
    """Robustly fit C = transmission * B + premultiplied watermark color."""
    weights = valid.astype(np.float32)
    observed = np.nan_to_num(observed)
    background = np.nan_to_num(background)
    for _ in range(4):
        count = np.maximum(weights.sum(axis=0), 1)
        xm = (background * weights).sum(axis=0) / count
        ym = (observed * weights).sum(axis=0) / count
        variance = ((background - xm) ** 2 * weights).sum(axis=0) / count
        covariance = ((background - xm) * (observed - ym) * weights).sum(axis=0) / count
        transmission = np.median(np.clip(covariance / np.maximum(variance, 1), .5, 1), axis=2)
        color = np.clip(ym - transmission[:, :, None] * xm, 0, (1 - transmission[:, :, None]) * 255)
        error = np.abs(observed - (background * transmission[None, :, :, None] + color[None]))
        weights *= np.minimum(1, 6 / np.maximum(error, 1))
    reliable = (valid.sum(axis=0).min(axis=2) >= 3) & (np.median(variance, axis=2) > 60)
    transmission[~reliable] = 1
    color[~reliable] = 0
    return transmission, color


def suppress_halo(corrected, repaired, strokes, requested, strength=.6):
    """Clean only the transition band; retain ink cores and connected dark detail."""
    strength = float(np.clip(strength, 0, 1))
    core = strokes & requested
    if strength == 0 or not core.any():
        return corrected.copy()
    zone = (cv2.dilate(core.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & requested
    gray = cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY).astype(np.float32)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    seeds = cv2.erode(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    count, labels = cv2.connectedComponents(core.astype(np.uint8))
    # An isolated thin stroke may have no eroded center; keep the whole component.
    for label in range(1, count):
        component = labels == label
        if not seeds[component].any():
            seeds[component] = True
    candidates = ((background - gray) > 12) & zone
    _, labels = cv2.connectedComponents((candidates | seeds).astype(np.uint8))
    keep = np.isin(labels, np.unique(labels[seeds])) & (labels > 0)
    distance = cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5)
    weight = np.clip((2 - distance) / 2, 0, 1)
    clean_background = cv2.medianBlur(repaired, 9)
    amount = ((1 - weight) * strength * zone)[:, :, None]
    output = np.rint(corrected * (1 - amount) + clean_background * amount).astype(np.uint8)
    output[~zone] = corrected[~zone]
    return output


def unmix_watermark(image, mask, repair):
    if max(image.size) > 1600:
        raise ValueError('重复水印去色目前支持长边不超过 1600 像素；大图请选 LaMa 局部修复')
    full, info = detect_watermark_mask(image, preserve_text=False)
    if not info['regions']:
        raise ValueError('未找到可靠的重复水印，无法估计透明层，请选 LaMa 局部修复')
    limited, _ = detect_watermark_mask(image, preserve_text=True)
    dx, dy = info['period']
    rgb = np.asarray(image.convert('RGB'), np.float32)
    h, w = rgb.shape[:2]
    detected = np.asarray(full) > 0
    requested = np.asarray(mask) > 0
    strokes = detected & (np.asarray(limited) == 0)
    stroke_zone = (cv2.dilate(strokes.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & requested
    if not stroke_zone.any():
        return repair(image, mask)
    estimate = cv2.inpaint(rgb.astype(np.uint8), detected.astype(np.uint8) * 255, 3, cv2.INPAINT_NS)
    observations, backgrounds = [], []
    for y in range(0, h, dy):
        for x in range(0, w, dx):
            ch, cw = rgb[y:y+dy, x:x+dx].shape[:2]
            observed = np.full((dy, dx, 3), np.nan, np.float32)
            background = observed.copy()
            observed[:ch, :cw] = rgb[y:y+dy, x:x+dx]
            background[:ch, :cw] = estimate[y:y+dy, x:x+dx]
            valid = detected[y:y+dy, x:x+dx]
            observed[:ch, :cw][~valid] = np.nan
            background[:ch, :cw][~valid] = np.nan
            observations.append(observed)
            backgrounds.append(background)
    observed = np.asarray(observations)
    transmission, color = fit_layer(observed, np.asarray(backgrounds), np.isfinite(observed))
    repaired = np.asarray(repair(image, mask))
    output = repaired.copy()
    # In the stroke zone use only a pointwise color correction of original pixels.
    for y in range(0, h, dy):
        for x in range(0, w, dx):
            ch, cw = rgb[y:y+dy, x:x+dx].shape[:2]
            corrected = (rgb[y:y+ch, x:x+cw] - color[:ch, :cw]) / transmission[:ch, :cw, None]
            active = stroke_zone[y:y+ch, x:x+cw]
            output[y:y+ch, x:x+cw][active] = np.clip(corrected, 0, 255).astype(np.uint8)[active]
    output = suppress_halo(output, repaired, strokes, requested)
    output[~requested] = rgb[~requested]
    return Image.fromarray(output)
