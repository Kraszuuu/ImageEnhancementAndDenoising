"""Precompute frozen denoiser outputs for downstream training.

Examples:
    python scripts/precompute.py d-fixed
    python scripts/precompute.py pipeline-sources \
        --checkpoint checkpoints/denoising_cnn/seed0/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowlight.classical.denoisers import build_denoiser  # noqa: E402
from lowlight.metrics import resolve_device  # noqa: E402
from lowlight.models import build_model, denoise_full_image  # noqa: E402
from lowlight.training.brightening_datasets import (  # noqa: E402
    BrighteningRow,
    d_fixed_cache_path,
    load_brightening_rows,
    select_evenly,
)
from lowlight.training.checkpointing import CheckpointManager  # noqa: E402
from lowlight.training.pipeline_datasets import source_cache_path  # noqa: E402
from lowlight.utils.io import load_rgb  # noqa: E402

DEFAULT_SPLITS = (
    "lol_train.csv",
    "lolv2_train.csv",
    "lol_val.csv",
    "lolv2_val.csv",
)


def _d_fixed_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("d-fixed", help="precompute D_fixed outputs")
    parser.add_argument("--splits", nargs="*", default=list(DEFAULT_SPLITS))
    parser.add_argument(
        "--d-fixed",
        type=Path,
        default=ROOT / "configs" / "pipelines" / "d_fixed.yaml",
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "d_fixed_cache")
    parser.add_argument("--limit-per-dataset", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.set_defaults(func=d_fixed)


def _pipeline_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "pipeline-sources", help="precompute frozen CNN denoiser outputs"
    )
    parser.add_argument("--splits", nargs="*", default=list(DEFAULT_SPLITS))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "denoising_cnn" / "seed0" / "best.pt",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "outputs" / "pipeline_source_cache" / "cnn" / "seed0",
    )
    parser.add_argument("--limit-per-dataset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true")
    parser.set_defaults(func=pipeline_sources)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _d_fixed_parser(subparsers)
    _pipeline_parser(subparsers)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_rows(args: argparse.Namespace) -> list[BrighteningRow]:
    split_paths = [ROOT / "data" / "splits" / name for name in args.splits]
    rows: list[BrighteningRow] = load_brightening_rows(ROOT, split_paths)
    if args.limit_per_dataset > 0:
        rows = select_evenly(rows, args.limit_per_dataset)
    unique: dict[str, BrighteningRow] = {}
    for row in rows:
        unique.setdefault(row.image_id, row)
    return sorted(unique.values(), key=lambda row: row.image_id)


def d_fixed(args: argparse.Namespace) -> int:
    config = yaml.safe_load(args.d_fixed.read_text(encoding="utf-8"))
    denoiser = build_denoiser(str(config["name"]), dict(config["params"]))
    selected = selected_rows(args)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"images={len(selected)} cache={args.cache_dir} "
        f"d_fixed={config['name']} {config['params']}"
    )
    started = time.perf_counter()
    entries = []
    computed = 0
    skipped = 0
    for index, row in enumerate(selected, start=1):
        path = d_fixed_cache_path(args.cache_dir, row.image_id)
        if path.exists() and not args.force:
            skipped += 1
        else:
            image = load_rgb(row.low_path)
            fixed = denoiser.denoise(image)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, fixed.astype(np.float16))
            computed += 1
        entries.append(
            {
                "image_id": row.image_id,
                "dataset": row.dataset,
                "split": row.split,
                "cache_file": path.name,
                "sha256": sha256(path),
            }
        )
        if computed and computed % 10 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"  {index}/{len(selected)} computed={computed} skipped={skipped} "
                f"elapsed={elapsed:.0f}s"
            )

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "d_fixed_config": str(args.d_fixed.relative_to(ROOT)),
        "d_fixed_config_sha256": sha256(args.d_fixed),
        "d_fixed_name": config["name"],
        "d_fixed_params": config["params"],
        "dtype": "float16",
        "n_images": len(entries),
        "computed": computed,
        "skipped": skipped,
        "entries": entries,
    }
    (args.cache_dir / "cache_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"manifest={args.cache_dir / 'cache_manifest.json'} "
        f"computed={computed} skipped={skipped} "
        f"seconds={time.perf_counter() - started:.1f}"
    )
    return 0


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    sources: list[np.ndarray],
    device: torch.device,
) -> list[np.ndarray]:
    tensor = torch.from_numpy(np.stack(sources).astype(np.float32)).permute(0, 3, 1, 2).to(device)
    output = denoise_full_image(model, tensor)
    images = output.permute(0, 2, 3, 1).float().clamp(0.0, 1.0).cpu().numpy()
    return [image.astype(np.float64) for image in images]


def pipeline_sources(args: argparse.Namespace) -> int:
    if not args.checkpoint.exists():
        raise SystemExit(f"missing checkpoint: {args.checkpoint}")
    device = resolve_device(None if args.device == "auto" else args.device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(dict(payload["config"]["model"])).to(device).eval()
    CheckpointManager.load(args.checkpoint, model, device=device)
    model.eval()

    selected = selected_rows(args)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.cache_dir / "cache_manifest.json"
    checkpoint_sha = sha256(args.checkpoint)
    if manifest_path.exists() and not args.force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("checkpoint_sha256") != checkpoint_sha:
            raise SystemExit(
                "pipeline source cache was built from a different checkpoint; "
                "use --force to rebuild it"
            )

    print(
        f"images={len(selected)} cache={args.cache_dir} "
        f"checkpoint={args.checkpoint} device={device}"
    )
    started = time.perf_counter()
    entries = []
    computed = 0
    skipped = 0
    for start in range(0, len(selected), args.batch_size):
        batch = selected[start : start + args.batch_size]
        pending: list[tuple[BrighteningRow, Path]] = []
        sources = []
        for row in batch:
            path = source_cache_path(args.cache_dir, row.image_id)
            if path.exists() and not args.force:
                skipped += 1
                entries.append(
                    {
                        "image_id": row.image_id,
                        "dataset": row.dataset,
                        "split": row.split,
                        "cache_file": path.name,
                        "sha256": sha256(path),
                    }
                )
                continue
            pending.append((row, path))
            sources.append(load_rgb(row.low_path))
        if pending:
            outputs = predict_batch(model, sources, device)
            for (row, path), output in zip(pending, outputs, strict=True):
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, output.astype(np.float16))
                computed += 1
                entries.append(
                    {
                        "image_id": row.image_id,
                        "dataset": row.dataset,
                        "split": row.split,
                        "cache_file": path.name,
                        "sha256": sha256(path),
                    }
                )
        done = min(start + args.batch_size, len(selected))
        if computed and done % 40 == 0:
            print(
                f"  {done}/{len(selected)} computed={computed} skipped={skipped} "
                f"elapsed={time.perf_counter() - started:.0f}s"
            )

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "denoiser": "cnn",
        "checkpoint": str(args.checkpoint.relative_to(ROOT))
        if args.checkpoint.is_relative_to(ROOT)
        else str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "dtype": "float16",
        "n_images": len(entries),
        "computed": computed,
        "skipped": skipped,
        "entries": entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"manifest={manifest_path} "
        f"computed={computed} skipped={skipped} "
        f"seconds={time.perf_counter() - started:.1f}"
    )
    return 0


def main() -> int:
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
