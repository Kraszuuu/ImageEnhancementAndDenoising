"""Download, audit and prepare the project datasets.

Examples:
    python scripts/data.py download --dataset lol
    python scripts/data.py download --check
    python scripts/data.py audit
    python scripts/data.py manifests
    python scripts/data.py splits
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowlight.data.auditor import audit_all  # noqa: E402
from lowlight.data.downloader import (  # noqa: E402
    DATASETS,
    HfDatasetDownloader,
    record_backup_only,
    update_dataset_versions,
    validate_revision,
    verify_downloads,
)
from lowlight.data.grouping import assign_scene_ids  # noqa: E402
from lowlight.data.manifest import (  # noqa: E402
    load_audit,
    load_dataset_versions,
    read_csv,
    rows_from_report,
    write_checksums,
    write_csv,
)
from lowlight.data.splits import build_split_outputs  # noqa: E402


def _relative_path(path: str) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return candidate.as_posix()


def _download_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("download", help="download pinned datasets")
    parser.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--revision", default=None)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "dataset_versions.json",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--backup-only", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.set_defaults(func=download)


def _audit_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("audit", help="audit downloaded datasets")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--json",
        type=Path,
        default=ROOT / "results" / "audit" / "data_audit.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=ROOT / "Outdated" / "Plans" / "handouts" / "stage00" / "DATA_AUDIT.md",
    )
    parser.add_argument("--near-dup-threshold", type=int, default=8)
    parser.set_defaults(func=audit)


def _manifests_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("manifests", help="build dataset manifests")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--audit",
        type=Path,
        default=ROOT / "results" / "audit" / "data_audit.json",
    )
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "data" / "manifests")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--near-dup-threshold", type=int, default=4)
    parser.set_defaults(func=manifests)


def _splits_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("splits", help="build frozen dataset splits")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "combined.csv",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.18)
    parser.add_argument("--min-val-pairs", type=int, default=30)
    parser.set_defaults(func=splits)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _download_parser(subparsers)
    _audit_parser(subparsers)
    _manifests_parser(subparsers)
    _splits_parser(subparsers)
    return parser.parse_args()


def download(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.check:
        problems = verify_downloads(args.manifest, args.raw_root)
        if problems:
            for problem in problems:
                print(f"FAIL {problem}")
            return 1
        print("OK downloads and hashes verified")
        return 0

    if not args.dataset:
        print("error: --dataset is required unless --check is used", file=sys.stderr)
        return 2

    if args.revision is not None:
        validate_revision(args.revision)

    spec = DATASETS[args.dataset]
    if args.revision is not None:
        spec = replace(spec, revision=args.revision)

    if spec.status == "backup":
        if not args.backup_only:
            print(
                f"error: {spec.name} is backup only; pass --backup-only",
                file=sys.stderr,
            )
            return 2
        data = record_backup_only(spec, args.manifest)
        print(json.dumps(data[spec.name], indent=2))
        return 0

    downloader = HfDatasetDownloader(spec)
    result = downloader.fetcher(args.raw_root, force=args.force)
    result.path = _relative_path(result.path)
    update_dataset_versions(args.manifest, result)
    print(json.dumps(result.as_dict(), indent=2))
    return 0


def render_audit_markdown(report: dict) -> str:
    lines: list[str] = ["# Data audit (Stage 00)", ""]
    for name, data in report.items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"Root: `{data['root']}`")
        lines.append("")
        lines.append("### Counts")
        lines.append("")
        lines.append("| Split | Expected | Observed | Match |")
        lines.append("|---|---:|---:|:---:|")
        for split, check in data["count_checks"].items():
            lines.append(
                f"| {split} | {check['expected']} | {check['observed']} | "
                f"{'yes' if check['match'] else 'NO'} |"
            )
        lines.append("")
        dims = ", ".join(f"{d['width']}x{d['height']}" for d in data["dimensions"]) or "n/a"
        lines.append(f"- Dimensions observed: {dims}")
        expected = data.get("expected_dimensions")
        if expected:
            lines.append(
                f"- Expected dimensions (width x height): "
                f"{expected['width']}x{expected['height']}"
            )
        lines.append(f"- Modes observed: {', '.join(data['modes']) or 'n/a'}")
        lines.append("")
        lines.append("### Integrity")
        lines.append("")
        lines.append(f"- Corrupt or mismatched pairs: {len(data['corrupt'])}")
        for item in data["corrupt"][:20]:
            lines.append(f"  - `{item['split']}/{item['image_id']}`: {item['error']}")
        lines.append(f"- Non-image files: {sum(data['non_image_files'].values())}")
        for split, orphans in data["orphans"].items():
            if orphans["low"] or orphans["high"]:
                lines.append(
                    f"- Orphans in `{split}`: low={len(orphans['low'])}, "
                    f"high={len(orphans['high'])}"
                )
        lines.append("")
        lines.append("### Duplicates and leakage")
        lines.append("")
        lines.append(
            f"- Exact duplicate groups (SHA256): {len(data['exact_duplicate_groups'])}"
        )
        for group in data["exact_duplicate_groups"][:10]:
            lines.append(f"  - {', '.join(group)}")
        lines.append(
            f"- Near-duplicate threshold (pHash Hamming): "
            f"{data['near_duplicate_threshold']}"
        )
        for split, clusters in data["near_duplicate_clusters"].items():
            sizes = sorted((len(c) for c in clusters), reverse=True)
            lines.append(
                f"- `{split}` scene clusters (GT pHash): {len(clusters)} "
                f"(largest: {sizes[0] if sizes else 0})"
            )
        leakage = data["leakage"]
        lines.append(f"- Test leakage (exact SHA256): {len(leakage['exact_sha_hits'])}")
        lines.append(
            f"- Test leakage (pHash <= {leakage['phash_threshold']}): "
            f"{len(leakage['near_phash_hits'])}"
        )
        if leakage["near_phash_hits"]:
            for hit in leakage["near_phash_hits"][:10]:
                lines.append(f"  - test/{hit['test_image']} hamming={hit['hamming']}")
        lines.append("")
    return "\n".join(lines)


def audit(args: argparse.Namespace) -> int:
    report = audit_all(args.raw_root, args.near_dup_threshold)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_audit_markdown(report), encoding="utf-8")

    failures = 0
    for name, data in report.items():
        for split, check in data["count_checks"].items():
            if not check["match"]:
                print(
                    f"FAIL {name}/{split}: expected {check['expected']}, "
                    f"observed {check['observed']}"
                )
                failures += 1
        if data["corrupt"]:
            print(f"FAIL {name}: {len(data['corrupt'])} corrupt pairs")
            failures += 1
        if data["leakage"]["exact_sha_hits"]:
            print(f"FAIL {name}: exact test leakage")
            failures += 1
        for split, orphans in data["orphans"].items():
            if orphans["low"] or orphans["high"]:
                print(f"FAIL {name}/{split}: orphan files")
                failures += 1
        if sum(data["non_image_files"].values()):
            print(f"FAIL {name}: non-image files present")
            failures += 1
        print(
            f"{name}: train={data['observed_counts'].get('train')} "
            f"test={data['observed_counts'].get('test')} "
            f"dimensions={data['dimensions']} modes={data['modes']}"
        )
    print(f"report: {args.json}")
    print(f"markdown: {args.markdown}")
    return 1 if failures else 0


def manifests(args: argparse.Namespace) -> int:
    if args.audit.exists():
        report = load_audit(args.audit)
    else:
        report = audit_all(args.raw_root, args.near_dup_threshold)
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    versions = load_dataset_versions(args.manifest_dir / "dataset_versions.json")
    groupings = {}
    grouping_report = {}
    for dataset, data in report.items():
        grouping = assign_scene_ids(data["pairs"], threshold=args.near_dup_threshold)
        groupings[dataset] = grouping
        grouping_report[dataset] = {
            "threshold": grouping.threshold,
            "basis": "GT SHA256 + GT pHash Hamming",
            "n_pairs": grouping.n_pairs,
            "n_groups": grouping.n_groups,
            "largest_group": grouping.largest_group,
            "groups": {
                scene_id: [f"{split}/{image_id}" for split, image_id in groups]
                for scene_id, groups in grouping.groups.items()
            },
        }

    rows = rows_from_report(report, groupings, versions, ROOT)
    all_rows = []
    manifest_paths = []
    for dataset in sorted(report):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        name = "lolv2_real" if dataset == "lolv2-real" else "lol"
        path = args.manifest_dir / f"{name}.csv"
        write_csv(path, dataset_rows)
        manifest_paths.append(path)
        all_rows.extend(dataset_rows)
        print(f"{dataset}: {len(dataset_rows)} pairs -> {path}")

    combined = args.manifest_dir / "combined.csv"
    write_csv(combined, all_rows)
    manifest_paths.append(combined)

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    (args.splits_dir / "scene_grouping.json").write_text(
        json.dumps(grouping_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    versions_path = args.manifest_dir / "dataset_versions.json"
    if versions_path.exists():
        manifest_paths.append(versions_path)
    write_checksums(manifest_paths, args.manifest_dir / "checksums.sha256", ROOT)

    print(f"combined: {len(all_rows)} pairs -> {combined}")
    print(f"scene grouping -> {args.splits_dir / 'scene_grouping.json'}")
    print(f"checksums -> {args.manifest_dir / 'checksums.sha256'}")
    return 0


def splits(args: argparse.Namespace) -> int:
    rows = read_csv(args.manifest)
    manifest = build_split_outputs(
        rows,
        args.out_dir,
        seed=args.seed,
        val_fraction=args.val_fraction,
        min_val_pairs=args.min_val_pairs,
    )
    for dataset, counts in manifest["counts"].items():
        print(
            f"{dataset}: train={counts['train']} val={counts['val']} "
            f"test={counts['test']}"
        )
        overlap = manifest["scene_overlap"][dataset]
        print(
            f"  scenes: train_val={overlap['train_val_scenes']} "
            f"test={overlap['test_scenes']} shared={overlap['shared_scenes']}"
        )
    print(f"split manifest -> {args.out_dir / 'split_manifest.json'}")
    return 0


def main() -> int:
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
