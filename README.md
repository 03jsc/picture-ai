# Picture AI

在本机运行的图片高清恢复和局部修复工具。支持实时查看处理前后对比、手动调整水印蒙版，以及导出 PNG、JPG 和 WebP。项目不需要训练模型。

## 快速启动

推荐使用 Windows 64 位和 Python 3.12。在仓库目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

访问 [http://127.0.0.1:4188/](http://127.0.0.1:4188/)。之后也可双击 `start-picture-ai.bat` 启动。基础安装支持上传、蒙版、**快速像素修复**和导出；高清恢复将模型强度设为 0 可仅做 Lanczos 缩放。AI 推理需要另行安装依赖和权重。

图片由浏览器发送到本机服务处理，不发送到云端推理。界面图标从 CDN 加载；可选模型的下载需要网络。此服务面向单机使用，不建议直接暴露到公网。

## AI 模型

使用 [PyTorch 的安装说明](https://pytorch.org/get-started/previous-versions/)选择匹配硬件的 PyTorch 和 TorchVision，然后安装 AI 依赖。例如，Windows 上已验证的 NVIDIA CUDA 12.1 环境：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
```

无 NVIDIA 显卡可将上述 PyTorch 下载索引替换为 `https://download.pytorch.org/whl/cpu`；推理通常更慢。权重不随仓库分发，按需建立 `models/` 目录并从下列来源获取。仅加载可信来源的权重和代码。

| 用途 | 模型来源与本地位置 |
| --- | --- |
| 保真放大 | [SwinIR-M x2（DF2K）](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth) → `models/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth` |
| 通用增强 | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) → `models/RealESRGAN_x4plus.pth` |
| 局部修复 | [LaMa](https://github.com/advimman/lama) 的 [IOPaint TorchScript 权重](https://github.com/Sanster/models/releases/tag/add_big_lama) → `models/big-lama.pt` |
| 人脸增强（可选） | [GFPGAN v1.3](https://github.com/TencentARC/GFPGAN/releases/tag/v1.3.0) → `models/GFPGANv1.3.pth`；人脸检测、解析权重由 facexlib 在首次需要时下载至 `models/` |
| 人脸增强（可选） | [CodeFormer](https://github.com/sczhou/CodeFormer) 的 `codeformer.pth`，以及上游 `basicsr/archs/` 下的 `codeformer_arch.py`、`vqgan_arch.py`，均放入 `models/` |
| 创意重绘（可选） | 安装 `requirements-diffusion.txt`，将 [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) 的 Diffusers 模型目录放入 `models/sd15-inpainting/`；也可通过环境变量 `ALLOW_MODEL_DOWNLOAD=1` 允许按需下载 |

权重和第三方代码沿用各自许可。尤其是 [CodeFormer 的 NTU S-Lab License](https://github.com/sczhou/CodeFormer/blob/master/LICENSE)，在商用或再分发前应核对其限制。项目的 MIT 许可证不覆盖这些模型或第三方代码。

## 使用建议

- **高清恢复**：安装 SwinIR 后，默认使用保真放大，支持 1x、1.3x、2x，输入最多 800 万像素。需要 4x 或人脸增强时选 Real-ESRGAN。模型能改善边缘和部分纹理，但不能可靠还原已经丢失的真实细节。
- **去水印**：只处理本人拥有或获授权编辑的图片。LaMa 是默认修复方式；没有权重时可选快速像素修复。自动标记适合重复水印，不是 OCR。请检查红色蒙版并用笔刷或橡皮擦纠正漏选和误选。
- **字迹重叠**：重复水印去色适合长边不超过 1600 像素、能检测出重复排列的图片，需要 LaMa 处理其余区域。重叠处仍可能有残留或笔画损失。输出只回填蒙版内的像素；需要保留未选区像素时请导出 PNG。

## 开发与发布

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

单元测试不下载模型。没有 PyTorch 或私人课堂回归样图时，对应用例自动跳过。已获授权且用于原有课堂回归的本地样图可放在忽略目录 `private_samples/classroom.jpg`，不会随仓库发布。

- `index.html`、`app.js`、`styles.css`：页面与交互。
- `server.py`、`model_backend.py`、`superres_swinir.py`：本地 API 和模型推理。
- `watermark_detection.py`、`watermark_unmix.py`：蒙版识别与重复水印去色。
- [GitHub 首次发布与后续更新](docs/GITHUB.md) · [MIT License](LICENSE)
