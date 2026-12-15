"""Run and audit the released UWT-Net training protocol.

See REPRODUCIBILITY.md for unresolved author settings and dataset requirements.
"""
import argparse
import csv
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from tqdm import tqdm

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import albumentations as A
import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import yaml

from dataset import Dataset
from losses import BCEDiceLoss
from UWTNet import UWTNet

ROOT = Path(__file__).resolve().parent
SIZES = {"busi": 256, "glas": 512, "cvc": 256}
PAPER = {
    "busi": {"iou": [66.57, 0.56], "dice": [79.65, 0.56]},
    "glas": {"iou": [88.26, 0.29], "dice": [93.76, 0.16]},
    "cvc": {"iou": [86.08, 2.46], "dice": [92.46, 1.50]},
}


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_data(data_dir, dataset):
    """Validate prepared files and fingerprint their contents in sorted ID order."""
    directory = Path(data_dir).resolve() / dataset
    if not (directory / "images").is_dir():
        raise ValueError(f"Missing {directory / 'images'}. Use the prepared U-KAN data. "
                         "Dataset directory names must be lowercase busi, glas, cvc.")
    images = sorted((directory / "images").glob("*.png"))
    if len(images) < 3:
        raise ValueError(f"Need at least 3 PNG images in {directory / 'images'}")
    records, empty_masks, unusual_masks = [], 0, []
    for image_path in images:
        suffix = "_mask.png" if dataset == "busi" else ".png"
        mask_path = directory / "masks" / "0" / (image_path.stem + suffix)
        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Unreadable image or missing mask for {image_path.name}. "
                             f"Expected {mask_path}")
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask dimensions differ for {image_path.name}")
        values = np.unique(mask)
        if not set(values.tolist()).issubset({0, 1, 255}):
            unusual_masks.append(image_path.name)
        if 1 in values and 255 in values:
            unusual_masks.append(image_path.name)
        empty_masks += int(not mask.any())
        records.append({"id": image_path.stem, "image_sha256": digest(image_path),
                        "mask_sha256": digest(mask_path)})
    if unusual_masks:
        raise ValueError("Prepared binary masks must use 0/255 or 0/1 consistently "
                         f"within each image. Check {unusual_masks[:5]}")
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    result = {"dataset": dataset, "data_dir": str(Path(data_dir).resolve()),
              "count": len(records), "empty_masks": empty_masks,
              "fingerprint": fingerprint, "files": records}
    if dataset == "busi":
        result["busi_categories"] = {
            category: sum(r["id"].lower().startswith(category) for r in records)
            for category in ("benign", "malignant", "normal")
        }
    return result


def seed_everything(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(deterministic)
    if deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def transform(size, training):
    steps = [A.RandomRotate90(p=0.5), A.HorizontalFlip(p=0.5),
             A.VerticalFlip(p=0.5)] if training else []
    result = A.Compose(steps + [A.Resize(size, size), A.Normalize()])
    if hasattr(result, "set_random_seed"):
        result.set_random_seed(random.randrange(2**32))
    return result


def augmentation_state(transform):
    if not hasattr(transform, "py_random"):
        return None
    return {"python": transform.py_random.getstate(),
            "numpy": transform.random_generator.bit_generator.state,
            "children": [augmentation_state(child) for child in getattr(transform, "transforms", [])]}


def restore_augmentation_state(transform, state):
    if state is None:
        return
    transform.py_random.setstate(state["python"])
    transform.random_generator.bit_generator.state = state["numpy"]
    for child, child_state in zip(getattr(transform, "transforms", []), state["children"]):
        restore_augmentation_state(child, child_state)


def seed_augmentation_worker(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset.transform, "set_random_seed"):
        info.dataset.transform.set_random_seed(torch.initial_seed() % (2**32))


def loaders(config, manifest, data_dir=None):
    directory = Path(data_dir or config["data_dir"]) / config["dataset"]
    common = dict(img_dir=str(directory / "images"),
                  mask_dir=str(directory / "masks"), img_ext=".png",
                  mask_ext="_mask.png" if config["dataset"] == "busi" else ".png",
                  num_classes=1)
    train_set = Dataset(manifest["train_ids"], transform=transform(config["input_h"], True),
                        **common)
    val_set = Dataset(manifest["val_ids"], transform=transform(config["input_h"], False),
                      **common)
    kwargs = dict(batch_size=config["batch_size"], num_workers=config["num_workers"],
                  worker_init_fn=seed_augmentation_worker)
    train_loader = torch.utils.data.DataLoader(train_set, shuffle=True, drop_last=True,
                                              **kwargs)
    val_loader = torch.utils.data.DataLoader(val_set, shuffle=False, drop_last=False,
                                            **kwargs)
    return train_loader, val_loader


def counts(logits, target):
    pred = torch.sigmoid(logits).detach().cpu().numpy() > 0.5
    truth = target.detach().cpu().numpy() > 0.5
    axes = tuple(range(1, pred.ndim))
    intersection = (pred & truth).sum(axis=axes).astype(np.float64)
    union = (pred | truth).sum(axis=axes).astype(np.float64)
    return intersection, union


def scores(intersection, union):
    iou = (intersection + 1e-5) / (union + 1e-5)
    return iou, 2 * iou / (iou + 1)


class MetricAccumulator:
    """Preserve upstream batch scoring and also expose alternative aggregations."""
    def __init__(self):
        self.n = 0
        self.loss_sum = 0.0
        self.batch_iou = 0.0
        self.batch_dice = 0.0
        self.image_iou = 0.0
        self.image_dice = 0.0
        self.intersection = 0.0
        self.union = 0.0

    def update(self, logits, target, loss):
        inter, union = counts(logits, target)
        n = len(inter)
        batch_iou, batch_dice = scores(inter.sum(), union.sum())
        image_iou, image_dice = scores(inter, union)
        self.n += n
        self.loss_sum += float(loss) * n
        self.batch_iou += float(batch_iou) * n
        self.batch_dice += float(batch_dice) * n
        self.image_iou += float(image_iou.sum())
        self.image_dice += float(image_dice.sum())
        self.intersection += float(inter.sum())
        self.union += float(union.sum())

    def result(self):
        if not self.n:
            raise ValueError("No batches. Need at least batch_size training images "
                             "because upstream training uses drop_last=True.")
        global_iou, global_dice = scores(self.intersection, self.union)
        return {"loss": self.loss_sum / self.n,
                "iou": self.batch_iou / self.n, "dice": self.batch_dice / self.n,
                "image_iou": self.image_iou / self.n,
                "image_dice": self.image_dice / self.n,
                "global_iou": float(global_iou), "global_dice": float(global_dice)}


def pass_epoch(model, loader, criterion, device, optimizer=None, prediction_dir=None,
               offload_activations=False, scaler=None, amp=False, progress=False):
    model.train(optimizer is not None)
    meter = MetricAccumulator()
    with torch.set_grad_enabled(optimizer is not None):
        batches = tqdm(loader, desc="train" if optimizer is not None else "validation",
                       disable=not progress, mininterval=5, dynamic_ncols=True)
        for image, target, meta in batches:
            image, target = image.to(device), target.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            storage = (torch.autograd.graph.save_on_cpu(pin_memory=device.type == "cuda")
                       if offload_activations and optimizer is not None else nullcontext())
            with storage:
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=amp and device.type == "cuda"):
                    output = model(image)
                # Large masks can overflow reductions in FP16. Keep loss in FP32.
                loss = criterion(output.float(), target.float())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            meter.update(output.float(), target, loss.detach().item())
            if progress:
                batches.set_postfix(loss=f"{loss.item():.4f}")
            if prediction_dir is not None:
                masks = (torch.sigmoid(output).detach().cpu().numpy() > 0.5)
                for mask, image_id in zip(masks, meta["img_id"]):
                    path = Path(prediction_dir) / (image_id + ".png")
                    if not cv2.imwrite(str(path), mask[0].astype("uint8") * 255):
                        raise OSError(f"Cannot write {path}")
    return meter.result()


def runtime():
    packages = ("torch", "numpy", "opencv-python-headless", "albumentations",
                "albucore", "PyWavelets", "scikit-learn", "PyYAML")
    versions = {name: importlib.metadata.version(name) for name in packages}
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True)
    return {"python": sys.version, "packages": versions, "git_commit": result.stdout.strip(),
            "source_sha256": {name: digest(ROOT / name) for name in
                              ("reproduce.py", "UWTNet.py", "dataset.py", "losses.py",
                               "metrics.py", "requirements.txt")},
            "all_packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                             if d.metadata["Name"]},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_runtime": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def get_device(value):
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Fix the GPU driver or use --device cpu "
                         "for a small smoke test.")
    return device


def load_checkpoint(path, device):
    # Only load checkpoints you trust. PyTorch 1.13 uses pickle here.
    return torch.load(path, map_location=device, weights_only=False)


def train_one(args, dataset, split_seed, inspected):
    config = {
        "dataset": dataset, "data_dir": str(Path(args.data_dir).resolve()),
        "epochs": args.epochs, "batch_size": args.batch_size,
        "dataseed": split_seed, "training_seed": args.training_seed,
        "input_h": args.input_size or SIZES[dataset],
        "input_w": args.input_size or SIZES[dataset],
        "input_channels": 3, "num_classes": 1,
        "wave_level": args.wave_level, "model_size": args.model_size,
        "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 1e-4,
        "num_workers": args.num_workers, "deterministic": not args.upstream_cudnn,
        "preprocessing": "upstream_bgr_normalize_then_divide_255",
        "primary_metric": "upstream_sample_weighted_batch_iou_and_dice",
        "seed_provenance": "U-KAN split seeds inferred for UWT-Net",
        "offload_activations": getattr(args, "offload_activations", False),
        "amp": getattr(args, "amp", False),
        "augmentation_version": A.__version__,
    }
    name = (f"{dataset}_{args.model_size}_w{args.wave_level}_"
            f"split{split_seed}_init{args.training_seed}")
    run_dir = Path(args.output_dir).resolve() / name
    config["name"] = name
    device = get_device(args.device)
    if args.input_size and args.input_size % 16:
        raise ValueError("--input-size must be divisible by 16")
    seed_everything(args.training_seed, config["deterministic"])
    ids = [r["id"] for r in inspected["files"]]
    train_ids, val_ids = train_test_split(ids, test_size=0.2, random_state=split_seed)
    manifest = dict(inspected, train_ids=train_ids, val_ids=val_ids, split_seed=split_seed)
    if len(train_ids) < args.batch_size:
        raise ValueError(f"{dataset} has fewer training images than --batch-size")
    checkpoint = None
    if args.resume and (run_dir / "metrics.json").exists():
        print(f"{name} is already complete", flush=True)
        return run_dir
    if args.resume:
        if not (run_dir / "last.pth").exists():
            raise ValueError(f"No resume checkpoint at {run_dir / 'last.pth'}")
        checkpoint = load_checkpoint(run_dir / "last.pth", device)
        previous_config = dict(checkpoint["config"], data_dir=config["data_dir"])
        if previous_config != config:
            raise ValueError("Resume requires the same configuration, including total epochs.")
        saved_manifest = json.loads((run_dir / "manifest.json").read_text())
        previous_manifest = dict(saved_manifest, data_dir=manifest["data_dir"])
        if previous_manifest != manifest:
            raise ValueError("Dataset files or split changed since the saved run.")
        manifest = saved_manifest
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"{run_dir} already contains files. Use --resume or a new --output-dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        (run_dir / "config.yml").write_text(yaml.safe_dump(config))
        save_json(run_dir / "manifest.json", manifest)
        save_json(run_dir / "environment.json", runtime())
    criterion = BCEDiceLoss().to(device)
    model = UWTNet(3, 1, args.wave_level, args.model_size).to(device)
    optimizer = torch.optim.Adam([{"params": [parameter], "lr": config["lr"],
                                   "weight_decay": config["weight_decay"]}
                                  for parameter in model.parameters()])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=config["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"] and device.type == "cuda")
    train_loader, val_loader = loaders(config, manifest)
    best_iou, best_epoch, start = -1.0, None, 0
    history = []
    if checkpoint is not None:
        current_sources = runtime()["source_sha256"]
        if checkpoint["source_sha256"] != current_sources:
            raise ValueError("Source code changed since checkpoint. Use a new output directory.")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        best_iou, best_epoch = checkpoint["best_iou"], checkpoint["best_epoch"]
        history, start = checkpoint["history"], checkpoint["epoch"] + 1
        if checkpoint.get("augmentation_rng"):
            restore_augmentation_state(train_loader.dataset.transform,
                                       checkpoint["augmentation_rng"]["train"])
            restore_augmentation_state(val_loader.dataset.transform,
                                       checkpoint["augmentation_rng"]["validation"])
        random.setstate(checkpoint["random"])
        np.random.set_state(checkpoint["numpy"])
        torch.set_rng_state(checkpoint["torch"].cpu())
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
    source_hashes = runtime()["source_sha256"]
    print(f"{name} train={len(train_ids)} val={len(val_ids)} device={device}", flush=True)
    session_started = time.monotonic()
    stopped = False
    for epoch in range(start, args.epochs):
        epoch_started = time.monotonic()
        print(f"Epoch {epoch + 1}/{args.epochs}", flush=True)
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = pass_epoch(model, train_loader, criterion, device, optimizer,
                                   offload_activations=config["offload_activations"],
                                   scaler=scaler, amp=config["amp"], progress=True)
        val_metrics = pass_epoch(model, val_loader, criterion, device,
                                 amp=config["amp"], progress=True)
        scheduler.step()
        history.append({"epoch": epoch + 1, "lr": learning_rate,
                        "seconds": time.monotonic() - epoch_started,
                        **{f"train_{k}": v for k, v in train_metrics.items()},
                        **{f"val_{k}": v for k, v in val_metrics.items()}})
        if val_metrics["iou"] > best_iou:
            best_iou, best_epoch = val_metrics["iou"], epoch + 1
            torch.save(model.state_dict(), run_dir / "model.pth")
        with (run_dir / "log.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        state = {"config": config, "source_sha256": source_hashes, "epoch": epoch,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "history": history,
                 "scaler": scaler.state_dict(),
                 "augmentation_rng": {"train": augmentation_state(train_loader.dataset.transform),
                                      "validation": augmentation_state(val_loader.dataset.transform)},
                 "best_iou": best_iou, "best_epoch": best_epoch,
                 "random": random.getstate(), "numpy": np.random.get_state(),
                 "torch": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        torch.save(state, run_dir / "last.pth.tmp")
        (run_dir / "last.pth.tmp").replace(run_dir / "last.pth")
        print(f"epoch {epoch+1}/{args.epochs} lr={learning_rate:.6g} "
              f"val_iou={val_metrics['iou']:.4f} val_dice={val_metrics['dice']:.4f}",
              flush=True)
        time_limit = getattr(args, "time_limit_minutes", 0)
        epoch_limit = getattr(args, "stop_after_epochs", 0)
        if epoch + 1 < args.epochs and (
                (time_limit > 0 and time.monotonic() - session_started >= time_limit * 60)
                or (epoch_limit > 0 and epoch + 1 - start >= epoch_limit)):
            stopped = True
            print("Session limit reached. Checkpoint saved. Resume with --resume.", flush=True)
            break
    if stopped:
        save_json(run_dir / "status.json",
                  {"complete": False, "completed_epochs": history[-1]["epoch"],
                   "total_epochs": args.epochs, "best_iou": best_iou,
                   "last_epoch_seconds": history[-1]["seconds"]})
        return run_dir
    model.load_state_dict(load_checkpoint(run_dir / "model.pth", device), strict=True)
    evaluation = pass_epoch(model, val_loader, criterion, device,
                            amp=config["amp"], progress=True)
    save_json(run_dir / "metrics.json",
              {"config": config, "best_epoch": best_epoch,
               "dataset_fingerprint": manifest["fingerprint"], "metrics": evaluation})
    save_json(run_dir / "status.json",
              {"complete": True, "completed_epochs": args.epochs,
               "total_epochs": args.epochs, "best_iou": best_iou})
    return run_dir


def evaluate(args):
    run_dir = Path(args.run_dir).resolve()
    config = yaml.safe_load((run_dir / "config.yml").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    inspected = inspect_data(args.data_dir or config["data_dir"], config["dataset"])
    if inspected["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Dataset content differs from the saved manifest")
    seed_everything(config["training_seed"], config["deterministic"])
    device = get_device(args.device)
    model = UWTNet(3, 1, config["wave_level"], config["model_size"]).to(device)
    model.load_state_dict(load_checkpoint(run_dir / "model.pth", device), strict=True)
    _, val_loader = loaders(config, manifest, args.data_dir)
    prediction_dir = run_dir / "predictions" if args.save_predictions else None
    if prediction_dir:
        prediction_dir.mkdir(exist_ok=True)
    result = pass_epoch(model, val_loader, BCEDiceLoss().to(device), device,
                        prediction_dir=prediction_dir, amp=config.get("amp", False),
                        progress=True)
    save_json(run_dir / "evaluation.json", result)
    print(json.dumps(result, indent=2))


def summarize(run_dirs, ddof=0):
    groups = {}
    protocol_keys = ("dataset", "epochs", "batch_size", "training_seed", "input_h",
                     "model_size", "wave_level", "lr", "min_lr", "weight_decay",
                     "deterministic", "preprocessing", "primary_metric", "amp")
    for run_dir in run_dirs:
        value = json.loads((Path(run_dir) / "metrics.json").read_text())
        c = value["config"]
        key = tuple(c[k] for k in protocol_keys)
        groups.setdefault(key, []).append(value)
    summaries = []
    for values in groups.values():
        seeds = [v["config"]["dataseed"] for v in values]
        fingerprints = {v["dataset_fingerprint"] for v in values}
        if len(fingerprints) != 1 or len(seeds) != len(set(seeds)):
            raise ValueError("Cannot aggregate different datasets or duplicate split seeds")
        row = {"dataset": values[0]["config"]["dataset"], "runs": len(values),
               "split_seeds": seeds, "std_ddof": ddof,
               "protocol": {k: values[0]["config"][k] for k in protocol_keys}}
        for metric in ("iou", "dice", "image_iou", "image_dice", "global_iou", "global_dice"):
            data = np.array([v["metrics"][metric] * 100 for v in values])
            row[metric] = {"mean_percent": float(data.mean()),
                           "std_percent": float(data.std(ddof=ddof)) if len(data) > ddof
                           else None}
        row["paper_reference"] = PAPER[row["dataset"]]
        summaries.append(row)
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Validate prepared datasets without training")
    train = sub.add_parser("train", help="Train each requested dataset and split")
    for p in (check, train):
        p.add_argument("--data-dir", default="inputs")
        p.add_argument("--datasets", nargs="+", choices=list(SIZES), default=list(SIZES))
    train.add_argument("--output-dir", default="outputs/reproduction")
    train.add_argument("--split-seeds", nargs="+", type=int, default=[2981, 6142, 1187])
    train.add_argument("--training-seed", type=int, default=1029)
    train.add_argument("--epochs", type=int, default=400)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--num-workers", type=int, default=4)
    train.add_argument("--model-size", choices=["small", "mid", "large"], default="mid")
    train.add_argument("--wave-level", type=int, choices=[1, 2, 3], default=2)
    train.add_argument("--input-size", type=int, help="Override paper resolution for smoke tests")
    train.add_argument("--device", default="cuda")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--amp", action="store_true", help="Use CUDA FP16 autocast and gradient scaling")
    train.add_argument("--time-limit-minutes", type=float, default=600,
                       help="Stop at an epoch boundary after this session time budget")
    train.add_argument("--stop-after-epochs", type=int, default=0,
                       help="Stop after this many epochs this session, keeping the full schedule")
    train.add_argument("--offload-activations", action="store_true",
                       help="Store saved backward tensors in CPU RAM to reduce GPU memory")
    train.add_argument("--upstream-cudnn", action="store_true",
                       help="Enable the released cuDNN benchmark behavior and disable strict determinism")
    ev = sub.add_parser("evaluate", help="Evaluate a run using its saved split and batch size")
    ev.add_argument("--run-dir", required=True)
    ev.add_argument("--data-dir", help="Optional relocated dataset root")
    ev.add_argument("--device", default="cuda")
    ev.add_argument("--save-predictions", action="store_true")
    summary = sub.add_parser("summarize", help="Aggregate completed run directories")
    summary.add_argument("--run-dirs", nargs="+", required=True)
    summary.add_argument("--ddof", type=int, choices=[0, 1], default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(1)
    if hasattr(args, "device") and args.device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.command in ("check", "train"):
        inspected = {name: inspect_data(args.data_dir, name) for name in args.datasets}
        for value in inspected.values():
            print(json.dumps({k: v for k, v in value.items() if k != "files"}), flush=True)
    if args.command == "train":
        if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
            raise ValueError("epochs/batch-size must be positive and num-workers nonnegative")
        if args.input_size is not None and (args.input_size < 16 or args.input_size % 16):
            raise ValueError("--input-size must be at least 16 and divisible by 16")
        if len(args.split_seeds) != len(set(args.split_seeds)):
            raise ValueError("Duplicate split seeds")
        if len(args.datasets) != len(set(args.datasets)):
            raise ValueError("Duplicate datasets")
        dirs = [train_one(args, dataset, seed, inspected[dataset])
                for dataset in args.datasets for seed in args.split_seeds]
        complete = [directory for directory in dirs if (directory / "metrics.json").exists()]
        result = summarize(complete) if complete else []
        save_json(Path(args.output_dir) / "summary.json", result)
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "summarize":
        print(json.dumps(summarize(args.run_dirs, args.ddof), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
