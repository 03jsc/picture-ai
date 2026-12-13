from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any
from threading import Lock
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import superres_swinir

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
INPAINT_LOCK = Lock()


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def get_device_status() -> dict[str, Any]:
    torch_ready = False
    cuda_ready = False
    device_name = ""
    total_vram_gb = 0.0
    try:
        import torch

        torch_ready = True
        cuda_ready = torch.cuda.is_available()
        if cuda_ready:
            device_name = torch.cuda.get_device_name(0)
            total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    except Exception:
        pass

    sd_local = get_sd_model_source(local_only=True)
    realesrgan_weight = get_realesrgan_weight()
    gfpgan_weight = get_gfpgan_weight()
    codeformer_weight = get_codeformer_weight()
    codeformer_arch = get_codeformer_arch_path()
    codeformer_vqgan = get_codeformer_vqgan_path()
    return {
        "torch": torch_ready,
        "cuda": cuda_ready,
        "device": device_name,
        "vramGb": total_vram_gb,
        "diffusers": module_available("diffusers"),
        "transformers": module_available("transformers"),
        "accelerate": module_available("accelerate"),
        "opencv": module_available("cv2"),
        "lama": (MODELS_DIR / "big-lama.pt").is_file(),
        "realesrgan": module_available("realesrgan"),
        "swinir": torch_ready and module_available("basicsr") and superres_swinir.WEIGHT.is_file(),
        "gfpgan": module_available("gfpgan"),
        "codeformer": bool(codeformer_weight and codeformer_arch and codeformer_vqgan),
        "sdInpaintModel": str(sd_local) if sd_local else "",
        "sdRemoteAllowed": os.environ.get("ALLOW_MODEL_DOWNLOAD") == "1",
        "realEsrganWeight": str(realesrgan_weight) if realesrgan_weight else "",
        "gfpganWeight": str(gfpgan_weight) if gfpgan_weight else "",
        "codeformerWeight": str(codeformer_weight) if codeformer_weight else "",
        "codeformerArch": str(codeformer_arch) if codeformer_arch else "",
        "codeformerVqgan": str(codeformer_vqgan) if codeformer_vqgan else "",
        "faceDetectionWeight": str(MODELS_DIR / "detection_Resnet50_Final.pth")
        if (MODELS_DIR / "detection_Resnet50_Final.pth").exists()
        else "",
        "faceParsingWeight": str(MODELS_DIR / "parsing_parsenet.pth")
        if (MODELS_DIR / "parsing_parsenet.pth").exists()
        else "",
    }


def super_resolve(
    image: Image.Image,
    scale: float = 1.3,
    denoise: int = 0,
    sharpness: int = 20,
    face_enhance: bool = True,
    face_strength: int = 12,
    face_model: str = "none",
    restore_strength: int = 80,
    sr_model: str = "realesrgan",
) -> tuple[Image.Image, str]:
    scale = max(1.0, min(4.0, float(scale or 1.3)))
    face_strength = max(0, min(80, int(face_strength if face_strength is not None else 12)))
    face_model = (face_model or "none").strip().lower()
    if face_model not in ("none", "codeformer", "gfpgan"):
        raise ValueError("未知的人脸模型")
    if sr_model not in ("swinir", "realesrgan"):
        raise ValueError("未知的高清恢复模型")
    restore_strength = max(0, min(100, int(restore_strength)))
    denoise = max(0, min(80, int(denoise)))
    sharpness = max(0, min(140, int(sharpness)))
    source = ImageOps.exif_transpose(image).convert("RGB")

    def finish(output, engine):
        if restore_strength == 100:
            return output, engine
        original = source.resize(output.size, Image.Resampling.LANCZOS)
        return Image.blend(original, output, restore_strength / 100), engine

    if restore_strength == 0:
        size = (max(1, int(source.width * scale)), max(1, int(source.height * scale)))
        return source.resize(size, Image.Resampling.LANCZOS), f"Lanczos ({scale:g}x，模型强度为 0)"
    if not face_enhance or face_strength <= 0:
        face_model = "none"

    if sr_model == "swinir":
        if face_model != "none":
            raise ValueError("SwinIR 不叠加人脸增强；请关闭人脸模型或切换到 Real-ESRGAN")
        output = superres_swinir.restore(source, scale)
        output = postprocess_restored_image(output, source, scale, denoise, sharpness)
        return finish(output, f"SwinIR 保真放大 ({scale:g}x)")

    if face_model == "codeformer":
        try:
            output = super_resolve_codeformer(image, scale, denoise, sharpness, face_strength)
            return finish(output, f"Real-ESRGAN + CodeFormer ({scale:g}x)")
        except Exception as exc:
            print(f"CodeFormer portrait enhancement unavailable, falling back: {exc}")
            face_model = "none"

    if face_model == "gfpgan":
        try:
            output = super_resolve_gfpgan(image, scale, denoise, sharpness, face_strength)
            return finish(output, f"Real-ESRGAN + GFPGAN portrait ({scale:g}x)")
        except Exception as exc:
            print(f"GFPGAN portrait enhancement unavailable, falling back: {exc}")

    output = super_resolve_realesrgan(source, scale)
    output = postprocess_restored_image(output, source, scale, denoise, sharpness)
    return finish(output, f"Real-ESRGAN ({scale:g}x)")


def super_resolve_classic(image: Image.Image, scale: float, denoise: int, sharpness: int) -> Image.Image:
    original = ImageOps.exif_transpose(image).convert("RGB")
    source = original
    if scale > 1:
        source = source.resize((int(source.width * scale), int(source.height * scale)), Image.Resampling.LANCZOS)

    return postprocess_restored_image(source, original, scale, denoise, sharpness)


def super_resolve_realesrgan(image: Image.Image, scale: float) -> Image.Image:
    upsampler = create_realesrgan_upsampler()
    rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    output, _ = upsampler.enhance(bgr, outscale=scale)
    return Image.fromarray(np.ascontiguousarray(output[:, :, ::-1]))


def super_resolve_gfpgan(
    image: Image.Image,
    scale: float,
    denoise: int,
    sharpness: int,
    face_strength: int,
) -> Image.Image:
    gfpgan_weight = get_gfpgan_weight()
    if not gfpgan_weight:
        raise RuntimeError("GFPGANv1.3.pth is missing")
    if not module_available("gfpgan"):
        raise RuntimeError("gfpgan package is missing")

    import torch

    patch_torchvision_functional_tensor()
    patch_facexlib_model_loader()
    from gfpgan import GFPGANer

    source = ImageOps.exif_transpose(image).convert("RGB")
    bg_upsampler = create_realesrgan_upsampler()
    restorer = GFPGANer(
        model_path=str(gfpgan_weight),
        upscale=scale,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=bg_upsampler,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    bgr = np.array(source)[:, :, ::-1]
    _, _, restored = restorer.enhance(
        bgr,
        has_aligned=False,
        only_center_face=False,
        paste_back=True,
        weight=0.9,
    )
    if restored is None:
        raise RuntimeError("GFPGAN did not return a restored image")

    portrait = Image.fromarray(restored[:, :, ::-1])
    base = super_resolve_realesrgan(source, scale)
    if portrait.size != base.size:
        portrait = portrait.resize(base.size, Image.Resampling.LANCZOS)

    blend = compute_face_blend_strength(source, scale, face_strength)
    output = Image.blend(base, portrait, blend)
    return postprocess_restored_image(output, source, scale, denoise, sharpness)


def super_resolve_codeformer(
    image: Image.Image,
    scale: float,
    denoise: int,
    sharpness: int,
    face_strength: int,
) -> Image.Image:
    if not get_codeformer_weight():
        raise RuntimeError("codeformer.pth is missing")

    patch_torchvision_functional_tensor()
    patch_facexlib_model_loader()

    import cv2
    import torch
    from basicsr.utils import img2tensor, tensor2img
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    from torchvision.transforms.functional import normalize

    net = load_codeformer_net()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = ImageOps.exif_transpose(image).convert("RGB")
    bgr = np.array(source)[:, :, ::-1]

    helper = FaceRestoreHelper(
        scale,
        face_size=512,
        crop_ratio=(1, 1),
        det_model="retinaface_resnet50",
        save_ext="png",
        use_parse=True,
        device=device,
        model_rootpath=str(MODELS_DIR),
    )
    helper.clean_all()
    helper.read_image(bgr)
    helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
    helper.align_warp_face()
    if not helper.cropped_faces:
        raise RuntimeError("No face detected for CodeFormer")

    blend_values: list[float] = []
    for cropped_face in helper.cropped_faces:
        fidelity, face_blend = compute_codeformer_face_profile(cropped_face, face_strength)
        face_tensor = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
        normalize(face_tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        face_tensor = face_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            restored = net(face_tensor, w=fidelity, adain=True)[0]
            restored_face = tensor2img(restored, rgb2bgr=True, min_max=(-1, 1))
        helper.add_restored_face(restored_face.astype("uint8"))
        blend_values.append(face_blend)

    base = super_resolve_realesrgan(source, scale)
    helper.get_inverse_affine(None)
    restored_bgr = helper.paste_faces_to_input_image(upsample_img=np.array(base)[:, :, ::-1])
    if restored_bgr is None:
        raise RuntimeError("CodeFormer did not return a restored image")

    portrait = Image.fromarray(cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB))
    if portrait.size != base.size:
        portrait = portrait.resize(base.size, Image.Resampling.LANCZOS)
    blend = sum(blend_values) / len(blend_values) if blend_values else 0.18
    blend = max(0.08, min(0.32, blend))
    output = Image.blend(base, portrait, blend)
    return postprocess_restored_image(output, source, scale, denoise, sharpness)


def postprocess_restored_image(
    image: Image.Image,
    source: Image.Image,
    scale: float,
    denoise: int,
    sharpness: int,
) -> Image.Image:
    restored = image.convert("RGB")
    original = ImageOps.exif_transpose(source).convert("RGB")
    if original.size != restored.size:
        original = original.resize(restored.size, Image.Resampling.LANCZOS)
    if denoise > 0:
        import cv2
        pixels = np.asarray(restored)
        filtered = cv2.bilateralFilter(pixels, 5, max(1, denoise / 2), 2)
        restored = Image.blend(restored, Image.fromarray(filtered), min(1, denoise / 80))
    if sharpness > 0:
        restored = restored.filter(ImageFilter.UnsharpMask(radius=.65, percent=int(sharpness), threshold=3))
    return restored


def compute_source_preservation(source: Image.Image, scale: float, denoise: int, sharpness: int) -> float:
    detail = estimate_detail_score(source)
    preserve = 0.12 + min(0.10, detail / 24.0)
    if scale <= 1.35:
        preserve += 0.05
    elif scale >= 2.0:
        preserve -= 0.03
    preserve -= min(0.03, max(0, denoise) / 1800.0)
    preserve += min(0.02, max(0, sharpness) / 800.0)
    return max(0.08, min(0.30, preserve))


def compute_face_blend_strength(source: Image.Image, scale: float, face_strength: int) -> float:
    detail = estimate_detail_score(source)
    blend = 0.10 + min(0.11, detail / 26.0)
    if scale <= 1.35:
        blend += 0.03
    elif scale >= 2.0:
        blend -= 0.02
    blend += min(0.08, max(0, face_strength) / 900.0)
    return max(0.08, min(0.32, blend))


def compute_codeformer_face_profile(cropped_face: np.ndarray, face_strength: int) -> tuple[float, float]:
    face_rgb = np.ascontiguousarray(cropped_face[:, :, ::-1].astype("uint8"))
    detail = estimate_detail_score(Image.fromarray(face_rgb))
    if detail >= 2.2:
        fidelity = 0.97
        blend = 0.11
    elif detail >= 1.8:
        fidelity = 0.95
        blend = 0.15
    else:
        fidelity = 0.91
        blend = 0.20
    fidelity -= min(0.07, max(0, face_strength) / 1200.0)
    blend += min(0.10, max(0, face_strength) / 900.0)
    return max(0.82, min(0.985, fidelity)), max(0.08, min(0.32, blend))


def estimate_detail_score(image: Image.Image) -> float:
    gray = np.asarray(ImageOps.exif_transpose(image).convert("L"), dtype=np.float32)
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return 0.0
    horizontal = float(np.mean(np.abs(gray[:, 1:] - gray[:, :-1])))
    vertical = float(np.mean(np.abs(gray[1:, :] - gray[:-1, :])))
    return horizontal * 0.65 + vertical * 0.35


@lru_cache(maxsize=1)
def create_realesrgan_upsampler():
    weight = get_realesrgan_weight()
    if not weight:
        raise RuntimeError("Real-ESRGAN weight file is missing")
    if not module_available("realesrgan"):
        raise RuntimeError("realesrgan package is missing")

    import torch
    patch_torchvision_functional_tensor()
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    upsampler = RealESRGANer(
        scale=4,
        model_path=str(weight),
        model=model,
        tile=256,
        tile_pad=10,
        pre_pad=0,
        half=torch.cuda.is_available(),
        gpu_id=0 if torch.cuda.is_available() else None,
    )
    return upsampler


def patch_torchvision_functional_tensor() -> None:
    try:
        import sys
        import types
        from torchvision.transforms.functional import rgb_to_grayscale

        module_name = "torchvision.transforms.functional_tensor"
        if module_name not in sys.modules:
            shim = types.ModuleType(module_name)
            shim.rgb_to_grayscale = rgb_to_grayscale
            sys.modules[module_name] = shim
    except Exception:
        pass


def patch_facexlib_model_loader() -> None:
    try:
        import facexlib.detection as detection
        import facexlib.parsing as parsing
        import facexlib.utils.misc as misc

        original = getattr(misc, "_picture_ai_original_load_file_from_url", None) or misc.load_file_from_url
        misc._picture_ai_original_load_file_from_url = original

        def load_file_from_local_models(
            url: str,
            model_dir: str | None = None,
            progress: bool = True,
            file_name: str | None = None,
            save_dir: str | None = None,
        ) -> str:
            filename = file_name or Path(urlparse(url).path).name
            local = MODELS_DIR / filename
            if local.exists():
                return str(local)
            return original(url, model_dir=model_dir, progress=progress, file_name=file_name, save_dir=str(MODELS_DIR))

        misc.load_file_from_url = load_file_from_local_models
        detection.load_file_from_url = load_file_from_local_models
        parsing.load_file_from_url = load_file_from_local_models
    except Exception:
        pass


@lru_cache(maxsize=1)
def load_codeformer_net():
    weight = get_codeformer_weight()
    arch_path = get_codeformer_arch_path()
    vqgan_path = get_codeformer_vqgan_path()
    if not weight or not arch_path or not vqgan_path:
        raise RuntimeError("CodeFormer files are missing")

    import importlib.util
    import torch

    patch_torchvision_functional_tensor()

    vq_spec = importlib.util.spec_from_file_location("basicsr.archs.vqgan_arch", vqgan_path)
    if not vq_spec or not vq_spec.loader:
        raise RuntimeError("Cannot load vqgan_arch.py")
    vq_module = importlib.util.module_from_spec(vq_spec)
    sys.modules["basicsr.archs.vqgan_arch"] = vq_module
    vq_spec.loader.exec_module(vq_module)

    arch_spec = importlib.util.spec_from_file_location("picture_codeformer_arch", arch_path)
    if not arch_spec or not arch_spec.loader:
        raise RuntimeError("Cannot load codeformer_arch.py")
    arch_module = importlib.util.module_from_spec(arch_spec)
    arch_spec.loader.exec_module(arch_module)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = arch_module.CodeFormer(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(device)
    checkpoint = torch.load(str(weight), map_location="cpu")
    net.load_state_dict(checkpoint["params_ema"])
    net.eval()
    return net


def inpaint_image(
    image: Image.Image,
    mask: Image.Image,
    prompt: str = "",
    negative_prompt: str = "",
    strength: float = 0.82,
    steps: int = 24,
    guidance: float = 7.0,
    use_ai: bool = False,
    method: str | None = None,
) -> tuple[Image.Image, str]:
    source = ImageOps.exif_transpose(image).convert("RGB")
    mask_l = normalize_mask(mask, source.size)
    if not mask_has_content(mask_l):
        raise ValueError("请先标记需要修复/去水印的区域")

    method = method or ("sd15" if use_ai else "lama")
    if method not in ("lama", "local", "sd15", "unmix"):
        raise ValueError("未知的去水印方式")
    if np.all(np.asarray(mask_l) > 0):
        raise ValueError("蒙版覆盖了整张图片，请缩小标记范围")
    with INPAINT_LOCK:
        if method == "unmix":
            from watermark_unmix import unmix_watermark
            return unmix_watermark(source, mask_l, inpaint_lama), "重复水印去色 + LaMa"
        if method == "sd15":
            output = inpaint_sd15(source, mask_l, prompt, negative_prompt, strength, steps, guidance)
            return output, "SD 1.5 局部重绘"
        if method == "lama":
            return inpaint_lama(source, mask_l), "LaMa 局部修复"
        return inpaint_classic(source, mask_l), "OpenCV 像素修复"


def normalize_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    if mask.size != size:
        raise ValueError("蒙版与原图尺寸不一致，请重新标记")
    rgba = mask.convert("RGBA")
    alpha = rgba.getchannel("A")
    mask_l = alpha if alpha.getextrema()[0] < 255 else mask.convert("L")
    mask_l = mask_l.point(lambda value: 255 if value > 16 else 0)
    return mask_l


def mask_has_content(mask: Image.Image) -> bool:
    return bool(np.any(np.asarray(mask) > 0))


def inpaint_classic(image: Image.Image, mask: Image.Image) -> Image.Image:
    if module_available("cv2"):
        import cv2

        image_np = np.array(image.convert("RGB"))
        mask_np = np.array(mask.convert("L"))
        bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        repaired = cv2.inpaint(bgr, mask_np, 3, cv2.INPAINT_NS)
        repaired = cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)
        repaired[mask_np == 0] = image_np[mask_np == 0]
        return Image.fromarray(repaired)

    raise RuntimeError("缺少 OpenCV，请安装项目 requirements.txt")


@lru_cache(maxsize=1)
def load_lama_model():
    import torch

    path = MODELS_DIR / "big-lama.pt"
    if not path.is_file():
        raise RuntimeError("缺少 models/big-lama.pt，可先选择快速像素修复")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.jit.load(str(path), map_location=device).eval(), device


def inpaint_lama(image: Image.Image, mask: Image.Image) -> Image.Image:
    import torch

    model, device = load_lama_model()
    rgb = np.asarray(image.convert("RGB"))
    selected = np.asarray(mask) > 0
    output = rgb.copy()
    h, w = selected.shape
    # Native-resolution tiles with context keep memory bounded and avoid shrinking text.
    with torch.inference_mode():
        for y in range(0, h, 512):
            for x in range(0, w, 512):
                bottom, right = min(h, y + 512), min(w, x + 512)
                active = selected[y:bottom, x:right]
                if not active.any():
                    continue
                x0, y0, x1, y1 = max(0, x - 96), max(0, y - 96), min(w, right + 96), min(h, bottom + 96)
                crop = rgb[y0:y1, x0:x1].astype(np.float32) / 255
                cmask = selected[y0:y1, x0:x1].astype(np.float32)
                ph, pw = (-crop.shape[0]) % 8, (-crop.shape[1]) % 8
                crop = np.pad(crop, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
                cmask = np.pad(cmask, ((0, ph), (0, pw)), mode="symmetric")
                tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy())[None].to(device)
                mtensor = torch.from_numpy(cmask.copy())[None, None].to(device)
                prediction = model(tensor, mtensor)[0].permute(1, 2, 0).cpu().numpy()
                prediction = np.clip(prediction * 255, 0, 255).astype(np.uint8)
                core = prediction[y-y0:bottom-y0, x-x0:right-x0]
                output[y:bottom, x:right][active] = core[active]
    return Image.fromarray(output)


def inpaint_sd15(
    image: Image.Image,
    mask: Image.Image,
    prompt: str,
    negative_prompt: str,
    strength: float,
    steps: int,
    guidance: float,
) -> Image.Image:
    source = get_sd_model_source(local_only=False)
    if not source:
        raise RuntimeError("SD 1.5 inpainting model is not downloaded")

    pipe = load_sd_inpaint_pipeline(str(source))
    work_image, work_mask, restore_size = fit_for_diffusion(image, mask, max_edge=768)
    prompt = prompt.strip() or "clean realistic image, seamless repaired area, preserve original structure"
    negative_prompt = negative_prompt.strip() or "text artifacts, watermark, logo, blurry, distorted, extra details"
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=work_image,
        mask_image=work_mask,
        num_inference_steps=max(8, min(45, int(steps or 24))),
        guidance_scale=max(1.0, min(14.0, float(guidance or 7.0))),
        strength=max(0.2, min(0.98, float(strength or 0.82))),
    ).images[0]
    result = result.resize(restore_size, Image.Resampling.LANCZOS)
    return Image.composite(result, image, mask)


@lru_cache(maxsize=1)
def load_sd_inpaint_pipeline(model_source: str):
    if not module_available("diffusers"):
        raise RuntimeError("diffusers package is missing")

    import torch
    from diffusers import StableDiffusionInpaintPipeline

    kwargs: dict[str, Any] = {"torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_source,
        local_files_only=os.environ.get("ALLOW_MODEL_DOWNLOAD") != "1",
        safety_checker=None,
        requires_safety_checker=False,
        variant="fp16" if torch.cuda.is_available() else None,
        use_safetensors=True,
        **kwargs,
    )
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    return pipe


def fit_for_diffusion(image: Image.Image, mask: Image.Image, max_edge: int) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    width, height = image.size
    ratio = min(1.0, max_edge / max(width, height))
    target_w = max(64, int(width * ratio) // 8 * 8)
    target_h = max(64, int(height * ratio) // 8 * 8)
    target = (target_w, target_h)
    return (
        image.resize(target, Image.Resampling.LANCZOS),
        mask.resize(target, Image.Resampling.BILINEAR),
        (width, height),
    )


def get_sd_model_source(local_only: bool) -> str | Path | None:
    env_path = os.environ.get("SD_INPAINT_MODEL", "").strip()
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path
    local = MODELS_DIR / "sd15-inpainting"
    if local.exists():
        return local
    if not local_only and os.environ.get("ALLOW_MODEL_DOWNLOAD") == "1":
        return SD_MODEL_ID
    return None


def get_realesrgan_weight() -> Path | None:
    env_path = os.environ.get("REAL_ESRGAN_MODEL", "").strip()
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path
    for name in ("RealESRGAN_x4plus.pth", "RealESRGAN_x4plus_anime_6B.pth"):
        path = MODELS_DIR / name
        if path.exists():
            return path
    return None


def get_gfpgan_weight() -> Path | None:
    env_path = os.environ.get("GFPGAN_MODEL", "").strip()
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path
    path = MODELS_DIR / "GFPGANv1.3.pth"
    if path.exists():
        return path
    return None


def get_codeformer_weight() -> Path | None:
    env_path = os.environ.get("CODEFORMER_MODEL", "").strip()
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path
    path = MODELS_DIR / "codeformer.pth"
    if path.exists():
        return path
    return None


def get_codeformer_arch_path() -> Path | None:
    env_path = os.environ.get("CODEFORMER_ARCH", "").strip()
    candidates = [
        Path(env_path) if env_path else None,
        ROOT / "codeformer" / "codeformer_arch.py",
        MODELS_DIR / "codeformer_arch.py",
    ]
    for path in candidates:
        if path and path.exists():
            return path
    return None


def get_codeformer_vqgan_path() -> Path | None:
    env_path = os.environ.get("CODEFORMER_VQGAN", "").strip()
    candidates = [
        Path(env_path) if env_path else None,
        ROOT / "codeformer" / "vqgan_arch.py",
        MODELS_DIR / "vqgan_arch.py",
    ]
    for path in candidates:
        if path and path.exists():
            return path
    return None
