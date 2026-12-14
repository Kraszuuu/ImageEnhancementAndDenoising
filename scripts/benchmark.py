"""Benchmark training steps and frozen CNN inference time.

Examples:
    python scripts/benchmark.py unet
    python scripts/benchmark.py timing
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowlight.models import build_model, count_parameters, denoise_full_image  # noqa: E402
from lowlight.training.checkpointing import CheckpointManager  # noqa: E402
from lowlight.utils.io import load_rgb, read_csv_rows, write_csv_rows  # noqa: E402
from lowlight.utils.noise import load_noise_config  # noqa: E402

LEVELS = ("clean", "low", "medium", "high")


def _unet_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("unet", help="benchmark compact U-Net training steps")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "environment")
    parser.add_argument(
        "--defaults",
        type=Path,
        default=ROOT / "configs" / "training" / "gpu_defaults.yaml",
    )
    parser.set_defaults(func=unet)


def _timing_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("timing", help="measure frozen CNN inference time")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=[
            ROOT / "checkpoints" / "denoising_cnn" / "seed0" / "best.pt",
            ROOT / "checkpoints" / "denoising_cnn" / "seed1" / "best.pt",
            ROOT / "checkpoints" / "denoising_cnn" / "seed2" / "best.pt",
        ],
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "denoising_cnn" / "evaluation" / "timing.csv",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=50)
    parser.set_defaults(func=timing)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _unet_parser(subparsers)
    _timing_parser(subparsers)
    return parser.parse_args()


def run_step(model, optimizer, inputs, target, *, amp: bool) -> float:
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
        output = model(inputs)
        loss = torch.nn.functional.l1_loss(output, target)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def timed_step(model, optimizer, inputs, target, *, amp: bool) -> tuple[float, float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    loss = run_step(model, optimizer, inputs, target, amp=amp)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000.0, loss


def unet(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    device = torch.device("cuda")
    torch.manual_seed(0)
    rows = []
    grid = product((32, 48, 64), (192, 256), (2, 4, 8), (True, False))
    for base, patch, batch, amp in grid:
        model = build_model({"base_channels": base, "depth": 4}).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        inputs = torch.rand(batch, 3, patch, patch, device=device)
        target = torch.rand_like(inputs)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.warmup):
            run_step(model, optimizer, inputs, target, amp=amp)
        samples = []
        losses = []
        for _ in range(args.repeats):
            step_ms, loss = timed_step(model, optimizer, inputs, target, amp=amp)
            samples.append(step_ms)
            losses.append(loss)
        peak = torch.cuda.max_memory_allocated() / 2**20
        rows.append(
            {
                "base_channels": base,
                "depth": 4,
                "params": count_parameters(model),
                "patch": patch,
                "batch": batch,
                "amp": amp,
                "repeat": len(samples),
                "median_ms": statistics.median(samples),
                "per_image_ms": statistics.median(samples) / batch,
                "min_ms": min(samples),
                "max_ms": max(samples),
                "peak_vram_mib": round(peak, 1),
                "oom": False,
                "loss": losses[-1],
            }
        )
        print(
            f"base={base} patch={patch} batch={batch} amp={amp} "
            f"median={rows[-1]['median_ms']:.1f} ms peak={peak:.0f} MiB"
        )
        del model, optimizer, inputs, target
        torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(
        args.out_dir / "unet_benchmark.csv",
        rows,
        [
            "base_channels",
            "depth",
            "params",
            "patch",
            "batch",
            "amp",
            "repeat",
            "median_ms",
            "per_image_ms",
            "min_ms",
            "max_ms",
            "peak_vram_mib",
            "oom",
            "loss",
        ],
    )

    selected = next(
        row
        for row in rows
        if row["base_channels"] == 32
        and row["patch"] == 256
        and row["batch"] == 4
        and row["amp"]
    )
    defaults = {
        "device": "cuda",
        "amp": True,
        "patch_size": 256,
        "batch_size": 4,
        "num_workers": 4,
        "grad_accum_steps": 1,
        "deterministic": True,
        "benchmark": {
            "source": "results/environment/unet_benchmark.csv",
            "base_channels": 32,
            "depth": 4,
            "repeats": args.repeats,
            "median_step_ms": round(selected["median_ms"], 2),
            "peak_vram_mib": selected["peak_vram_mib"],
            "note": "chosen for Stage 03; measured on RTX 3060 12 GB",
        },
    }
    args.defaults.parent.mkdir(parents=True, exist_ok=True)
    args.defaults.write_text(
        "# Frozen GPU defaults derived from results/environment/unet_benchmark.csv.\n"
        + yaml.safe_dump(defaults, sort_keys=False),
        encoding="utf-8",
    )
    environment = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(0),
        "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1),
    }
    (args.out_dir / "gpu.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )
    print(f"benchmark={args.out_dir / 'unet_benchmark.csv'}")
    print(f"defaults={args.defaults}")
    return 0


def timing(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    noise_config = load_noise_config(ROOT / "configs" / "data" / "noise.yaml")
    rows = read_csv_rows(ROOT / "data" / "splits" / "lol_test.csv") + read_csv_rows(
        ROOT / "data" / "splits" / "lolv2_test.csv"
    )
    dataset_rows = {
        dataset: next(row for row in rows if row["dataset"] == dataset)
        for dataset in sorted({row["dataset"] for row in rows})
    }
    timing_rows = []
    for checkpoint in args.checkpoints:
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        seed = int(payload.get("seed", 0))
        model = build_model(payload["config"]["model"]).to(device).eval()
        CheckpointManager.load(checkpoint, model, device=device)
        model.eval()
        for dataset, row in dataset_rows.items():
            clean = load_rgb(ROOT / row["low_path"])
            for level in LEVELS:
                noisy = noise_config.add(clean, level, image_id=row["low_path"])
                tensor = (
                    torch.from_numpy(noisy).permute(2, 0, 1).unsqueeze(0).float().to(device)
                )
                with torch.no_grad():
                    for _ in range(args.warmup):
                        denoise_full_image(model, tensor)
                    torch.cuda.synchronize()
                    samples = []
                    for _ in range(args.iters):
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                        denoise_full_image(model, tensor)
                        torch.cuda.synchronize()
                        samples.append((time.perf_counter() - started) * 1000.0)
                array = np.asarray(samples)
                timing_rows.append(
                    {
                        "method": "cnn_unet",
                        "dataset": dataset,
                        "device": "cuda",
                        "seed": seed,
                        "noise_level": level,
                        "mean_ms": float(array.mean()),
                        "std_ms": float(array.std(ddof=1)),
                        "median_ms": float(np.median(array)),
                        "n": int(array.size),
                        "protocol": f"batch=1 warmup={args.warmup} iters={args.iters}",
                    }
                )
                print(
                    f"seed={seed} dataset={dataset} level={level} "
                    f"median={np.median(array):.2f} ms"
                )
                del tensor
        del model
        torch.cuda.empty_cache()
    write_csv_rows(
        args.out,
        timing_rows,
        [
            "method",
            "dataset",
            "device",
            "seed",
            "noise_level",
            "mean_ms",
            "std_ms",
            "median_ms",
            "n",
            "protocol",
        ],
    )
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "purpose": "corrected CNN timing after global warm-up; predictions unchanged",
        "warmup": args.warmup,
        "iters": args.iters,
        "gpu": torch.cuda.get_device_name(0),
    }
    args.out.with_name("timing_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"timing={args.out}")
    return 0


def main() -> int:
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
