"""GlaS and CVC inference and presentation. No training code is changed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import cv2
import numpy as np
import torch
from UWTNet import UWTNet

ROOT = Path(__file__).resolve().parent
PREPROCESSING = "upstream_bgr_normalize_then_divide_255"


def output_directory(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Write outputs inside {ROOT}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rgb(path):
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        # ClinicDB TIFF metadata makes OpenCV discard two stored RGB channels.
        import tifffile
        rgb = tifffile.imread(path)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an 8-bit RGB CVC TIFF")
        return np.ascontiguousarray(rgb)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def preprocess(rgb, height=256, width=256):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    # Same float32 multiply-add order as Albumentations Normalize.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
    denominator = 1.0 / (np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0)
    normalized = (resized.astype(np.float32) - mean) * denominator
    normalized /= 255.0  # Preserve the released Dataset's second division.
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)


def read_truth(path, height, width):
    if path is None:
        return None
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile
        mask = tifffile.imread(path)
    else:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.ndim != 2:
        raise ValueError(f"Expected a grayscale mask: {path}")
    mask = (mask > 0) if mask.max() <= 1 else (mask >= 128)
    return cv2.resize(mask.astype(np.uint8), (width, height),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


class SegmentationDemo:
    def __init__(self, checkpoint, device="cpu", config_path=None):
        self.checkpoint = Path(checkpoint).resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)
        # Do not fall back to unrestricted pickle for an unknown checkpoint.
        try:
            loaded = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError("Use the run's model.pth or a tensor-only state_dict. "
                             "Some last.pth files contain unsupported training RNG objects.") from exc
        config, provenance = {}, {}
        state = loaded
        if isinstance(loaded, dict):
            config = loaded.get("config", {})
            provenance = loaded.get("provenance", {})
            for key in ("state_dict", "model_state_dict", "model"):
                if isinstance(loaded.get(key), dict):
                    state = loaded[key]
                    break
        candidate = Path(config_path) if config_path else self.checkpoint.with_name("config.yml")
        if candidate.is_file():
            import yaml
            config = {**config, **(yaml.safe_load(candidate.read_text()) or {})}
        if not isinstance(state, dict) or not state or not all(
                isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError("Checkpoint does not contain a tensor-only UWTNet state_dict")
        state = {k.removeprefix("module."): v for k, v in state.items()}
        sizes = {32: "small", 64: "mid", 128: "large"}
        try:
            model_size = sizes[state["in_conv.weight"].shape[0]]
            channels = state["in_conv.weight"].shape[1]
            classes = state["final_conv.weight"].shape[0]
            levels = [int(m.group(1)) for key in state
                      if (m := re.search(r"\.wavelet_convs\.(\d+)\.weight$", key))]
            wave_level = max(levels) + 1
        except (KeyError, ValueError) as exc:
            raise ValueError("Cannot identify this checkpoint as UWTNet") from exc
        if channels != 3 or classes != 1:
            raise ValueError("The CVC demo requires 3 input channels and one binary output")
        dataset = str(config.get("dataset", "cvc")).lower().replace("_", "-")
        if dataset in {"cvc-clinicdb", "clinicdb"}:
            dataset = "cvc"
        if dataset not in {"cvc", "glas"}:
            raise ValueError(f"Unsupported dataset in config: {dataset}")
        self.dataset = dataset
        if config.get("model_size", model_size) != model_size or int(
                config.get("wave_level", wave_level)) != wave_level:
            raise ValueError("Checkpoint shapes disagree with its config")
        if config.get("preprocessing", PREPROCESSING) != PREPROCESSING:
            raise ValueError("Checkpoint preprocessing differs from this training pipeline")
        self.height = int(config.get("input_h", 512 if dataset == "glas" else 256))
        self.width = int(config.get("input_w", 512 if dataset == "glas" else 256))
        if min(self.height, self.width) <= 0 or self.height % 16 or self.width % 16:
            raise ValueError("Input dimensions must be positive multiples of 16")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use device='cpu'.")
        self.model = UWTNet(3, 1, wave_level, model_size)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.untrained = provenance.get("kind") == "untrained_pipeline_test"
        self.label = ("UNTRAINED - PIPELINE TEST ONLY" if self.untrained else
                      ("GlaS REFERENCE MODEL - use CVC weights for CVC results" if dataset == "glas" else
                       "CVC CHECKPOINT - user supplied"))
        self.info = {
            "checkpoint": str(self.checkpoint), "checkpoint_sha256": sha256(self.checkpoint),
            "dataset": dataset, "model_size": model_size, "wave_level": wave_level, "input_h": self.height,
            "input_w": self.width, "device": str(self.device), "label": self.label,
            "preprocessing": PREPROCESSING, "provenance": provenance,
        }

    @torch.inference_mode()
    def predict(self, image_path, mask_path=None, threshold=0.5):
        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1")
        rgb = read_rgb(image_path)
        x = preprocess(rgb, self.height, self.width).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        probability = self.model(x).sigmoid()[0, 0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        probability = probability.float().cpu().numpy()
        if not np.isfinite(probability).all():
            raise ValueError("Model returned non-finite probabilities")
        prediction = probability > threshold
        truth = read_truth(mask_path, self.height, self.width)
        scores = {}
        if truth is not None:
            intersection = float((prediction & truth).sum())
            union = float((prediction | truth).sum())
            iou = (intersection + 1e-5) / (union + 1e-5)
            scores = {"iou": iou, "dice": 2 * iou / (1 + iou)}
        return {"image": rgb, "probability": probability, "prediction": prediction,
                "truth": truth, "image_path": str(Path(image_path).resolve()),
                "mask_path": str(Path(mask_path).resolve()) if mask_path else None,
                "threshold": threshold, "forward_seconds": elapsed, "scores": scores}


def _text(frame, text, xy, scale=0.6, color=(220, 228, 239)):
    cv2.putText(frame, str(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


def _panel(frame, pixels, x, y, width, height):
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=2)
    h, w = pixels.shape[:2]
    ratio = min(width / w, height / h)
    w, h = max(1, round(w * ratio)), max(1, round(h * ratio))
    resized = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_NEAREST)
    dx, dy = x + (width - w) // 2, y + (height - h) // 2
    frame[dy:dy+h, dx:dx+w] = resized


def presentation(result, info):
    frame = np.full((720, 1280, 3), (17, 23, 35), np.uint8)
    title = ("CVC-ClinicDB polyp segmentation" if info["dataset"] == "cvc" else
             "GlaS gland segmentation | reference demo")
    _text(frame, "UWT-Net | " + title, (32, 46), 0.85)
    label_color = (255, 181, 80) if "UNTRAINED" in info["label"] else (128, 220, 178)
    _text(frame, info["label"], (32, 82), 0.67, label_color)
    rgb, pred = result["image"], result["prediction"]
    native = cv2.resize(pred.astype(np.uint8), (rgb.shape[1], rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay = rgb.copy()
    overlay[native] = (0.58 * overlay[native] + 0.42 * np.array([40, 235, 120])).astype(np.uint8)
    contours, _ = cv2.findContours(native.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (40, 255, 130), 2)
    truth = result["truth"]
    if truth is None:
        heat = cv2.applyColorMap(np.uint8(result["probability"] * 255), cv2.COLORMAP_TURBO)
        extra, extra_title = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), "Probability (0 to 1)"
    else:
        extra = cv2.resize(truth.astype(np.uint8), (rgb.shape[1], rgb.shape[0]),
                           interpolation=cv2.INTER_NEAREST) * 255
        extra_title = "Ground truth (reference)"
    panels = [(rgb, "Input image"), (extra, extra_title),
              (native.astype(np.uint8) * 255, "Predicted mask"), (overlay, "Prediction overlay")]
    for i, (pixels, title) in enumerate(panels):
        x = 32 + i * 312
        _text(frame, title, (x, 147), 0.57)
        _panel(frame, pixels, x, 168, 288, 360)
    _text(frame, f"Image: {Path(result['image_path']).name}    Threshold: {result['threshold']:.2f}",
          (32, 570), 0.65)
    _text(frame, f"Model: {info['model_size']} | Wavelet levels: {info['wave_level']} | "
          f"Input: {info['input_w']} x {info['input_h']} | Device: {info['device']}",
          (32, 605), 0.58)
    if result["scores"]:
        scores = result["scores"]
        _text(frame, f"This image only: Dice {scores['dice']*100:.2f}% | IoU {scores['iou']*100:.2f}%"
              "  (model grid)", (32, 640), 0.62)
    else:
        _text(frame, "Green marks the predicted foreground. No ground truth supplied.", (32, 640), 0.62)
    _text(frame, "Still-image demonstration | Ground truth is never provided to the model",
          (32, 686), 0.52, (160, 174, 192))
    return frame


def save_result(result, info, output_dir):
    destination = output_directory(output_dir)
    stem = Path(result["image_path"]).stem
    native = cv2.resize(result["prediction"].astype(np.uint8),
                        (result["image"].shape[1], result["image"].shape[0]),
                        interpolation=cv2.INTER_NEAREST) * 255
    mask_path = destination / f"{stem}_prediction.png"
    preview_path = destination / f"{stem}_presentation.png"
    for path, pixels in [(mask_path, native),
                         (preview_path, cv2.cvtColor(presentation(result, info), cv2.COLOR_RGB2BGR))]:
        if not cv2.imwrite(str(path), pixels):
            raise IOError(f"Failed to write {path}")
    np.save(destination / f"{stem}_probability.npy", result["probability"])
    report = {k: v for k, v in result.items()
              if k not in {"image", "probability", "prediction", "truth"}}
    report["checkpoint"] = info
    report["metric_note"] = "Per-image metrics at model resolution; not the paper's batch-averaged score."
    (destination / f"{stem}_result.json").write_text(json.dumps(report, indent=2) + "\n")
    return preview_path


def export_video(results, info, path, seconds_per_image=3, fps=24):
    if not results or seconds_per_image <= 0 or fps <= 0:
        raise ValueError("Need results and positive duration/fps")
    path = Path(path).resolve()
    output_directory(path.parent)
    executable = shutil.which("ffmpeg")
    if not executable:
        try:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as exc:
            raise RuntimeError("MP4 export needs ffmpeg on PATH or imageio-ffmpeg.") from exc
    # No audio, H.264 + yuv420p for notebook/browser playback.
    command = [executable, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", str(fps), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "fast", "-crf", "20",
               "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    # A pipe keeps intermediate frames out of the filesystem.
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for result in results:
            frame = presentation(result, info).tobytes()
            for _ in range(round(seconds_per_image * fps)):
                process.stdin.write(frame)
        process.stdin.close()
        errors = process.stderr.read().decode(errors="replace")
        code = process.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed: {errors}")
    except BaseException:
        process.kill()
        process.wait()
        raise
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask")
    parser.add_argument("--config")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/demo/results"))
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    demo = SegmentationDemo(args.checkpoint, args.device, args.config)
    result = demo.predict(args.image, args.mask, args.threshold)
    print(save_result(result, demo.info, args.output_dir))
    print(json.dumps({"label": demo.label, "scores": result["scores"]}))
    if args.video:
        print(export_video([result], demo.info, Path(args.output_dir) / f"{demo.dataset}_demo.mp4"))


if __name__ == "__main__":
    main()
