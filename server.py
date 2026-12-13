from __future__ import annotations

import base64
import json
import mimetypes
import re
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from watermark_detection import detect_watermark_mask

from model_backend import get_device_status, inpaint_image, super_resolve, INPAINT_LOCK


ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 4188
MAX_BODY_BYTES = 48 * 1024 * 1024
STATIC_ROUTES = {"/", "/index.html", "/app.js", "/styles.css"}
DATA_URL_RE = re.compile(r"^data:(?P<mime>[-\w.]+/[-\w+.]+);base64,(?P<data>.+)$", re.S)


class PictureAIHandler(SimpleHTTPRequestHandler):
    server_version = "PictureAI/1.0"

    def translate_path(self, path: str) -> str:
        route = path.split("?", 1)[0].split("#", 1)[0].lstrip("/") or "index.html"
        target = (ROOT / route).resolve()
        try:
            target.relative_to(ROOT)
        except ValueError:
            target = ROOT / "index.html"
        return str(target)

    def send_head(self):
        if self.path.split("?", 1)[0] not in STATIC_ROUTES:
            self.send_error(HTTPStatus.NOT_FOUND)
            return None
        return super().send_head()

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/api/status":
            self._send_json(
                {
                    "server": self.server_version,
                    "python": sys.executable,
                    "root": str(ROOT),
                    "models": get_device_status(),
                }
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        try:
            route = self.path.split("?", 1)[0]
            if route == "/api/superres":
                self._handle_superres()
                return
            if route == "/api/inpaint":
                self._handle_inpaint()
                return
            if route == "/api/watermark-mask":
                payload = self._read_json()
                image = decode_data_url(required_str(payload, "image"))
                mask, details = detect_watermark_mask(
                    image, margin=clamp_int(payload.get("margin", 5), 0, 8),
                    preserve_text=payload.get("preserveText") is not False,
                )
                self._send_json({"mask": encode_data_url(mask), **details})
                return
            self._send_json({"error": "接口不存在"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001 - local tool should report useful errors.
            self._send_json({"error": f"处理失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_superres(self) -> None:
        payload = self._read_json()
        image = decode_data_url(required_str(payload, "image"))
        scale = clamp_float(payload.get("scale", 1.3), 1.0, 4.0)
        denoise = clamp_int(payload.get("denoise", 0), 0, 80)
        sharpness = clamp_int(payload.get("sharpness", 20), 0, 140)
        face_enhance = payload.get("faceEnhance") is not False
        face_strength = clamp_int(payload.get("faceStrength", 12), 0, 80)
        face_model = payload.get("faceModel") if isinstance(payload.get("faceModel"), str) else "none"
        restore_strength = clamp_int(payload.get("restoreStrength", 80), 0, 100)
        sr_model = payload.get("srModel", "realesrgan")
        with INPAINT_LOCK:
            output, engine = super_resolve(
                image, scale=scale, denoise=denoise, sharpness=sharpness,
                face_enhance=face_enhance, face_strength=face_strength,
                face_model=face_model, restore_strength=restore_strength, sr_model=sr_model,
            )
        self._send_image_payload(output, {"engine": engine})

    def _handle_inpaint(self) -> None:
        payload = self._read_json()
        if payload.get("rightsConfirmed") is not True:
            raise ValueError("请先确认图片为本人拥有或已获授权，且允许编辑/去水印")

        image = decode_data_url(required_str(payload, "image"))
        mask = decode_data_url(required_str(payload, "mask")).convert("RGBA")
        prompt = payload.get("prompt") if isinstance(payload.get("prompt"), str) else ""
        negative_prompt = payload.get("negativePrompt") if isinstance(payload.get("negativePrompt"), str) else ""
        strength = clamp_float(payload.get("strength", 0.82), 0.2, 0.98)
        steps = clamp_int(payload.get("steps", 24), 8, 45)
        guidance = clamp_float(payload.get("guidance", 7.0), 1.0, 14.0)
        method = payload.get("method", "lama")
        if method not in ("lama", "local", "sd15", "unmix"):
            raise ValueError("未知的去水印方式")
        output, engine = inpaint_image(
            image,
            mask,
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            steps=steps,
            guidance=guidance,
            method=method,
        )
        self._send_image_payload(output, {"engine": engine})

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            raise ValueError("请求体为空")
        if length > MAX_BODY_BYTES:
            raise ValueError("图片过大，请压缩后再试")

        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("请求 JSON 格式无效") from exc
        if not isinstance(payload, dict):
            raise ValueError("请求 JSON 必须是对象")
        return payload

    def _send_image_payload(self, image: Image.Image, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "image": encode_data_url(image),
            "width": image.width,
            "height": image.height,
        }
        if extra:
            payload.update(extra)
        self._send_json(payload)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        route = self.path.split("?", 1)[0].split("#", 1)[0]
        if route in ("", "/") or route.endswith((".html", ".css", ".js")):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        if path.endswith(".html"):
            return "text/html; charset=utf-8"
        if path.endswith(".css"):
            return "text/css; charset=utf-8"
        if path.endswith(".js"):
            return "text/javascript; charset=utf-8"
        return mimetypes.guess_type(path)[0] or "application/octet-stream"


def decode_data_url(value: str) -> Image.Image:
    match = DATA_URL_RE.match(value)
    if not match:
        raise ValueError("图片数据格式无效")
    raw = base64.b64decode(match.group("data"))
    try:
        image = Image.open(BytesIO(raw))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError("图片解码失败") from exc
    return image


def encode_data_url(image: Image.Image) -> str:
    image = image.convert("RGB")
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def required_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"缺少字段：{key}")
    return value


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = minimum
    return max(minimum, min(maximum, number))


def clamp_float(value: Any, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = minimum
    return max(minimum, min(maximum, number))


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), PictureAIHandler)
    print(f"Picture AI running at http://{HOST}:{PORT}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
