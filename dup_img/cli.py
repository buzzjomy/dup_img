"""Command-line interface for finding and moving duplicate Mac images & videos."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from . import __version__
from .deduplicator import (
    DEFAULT_WITHIN_PHOTOS_ALBUM,
    run_deduplication,
    run_within_deduplication,
    undo_from_manifest,
    write_manifest_json,
    write_report_csv,
)
from .hasher import HAS_PILLOW, HAS_SIPS
from .models import ScanSummary
from .photos_library import DEFAULT_PHOTOS_ALBUM, DEFAULT_PHOTOS_LIBRARY
from .scanner import list_external_volumes
from .video_hasher import describe_video_visual_backend, has_video_visual_backend

DEFAULT_DUPLICATES_DIR = Path("~/Pictures/Duplicates")
DEFAULT_CACHE_PATH = Path("~/.cache/dup_img/hashes.sqlite")


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="find_duplicates",
        description=(
            "Find images and videos on your Mac (regular folders and/or Apple Photos library) "
            "that already exist on a connected external hard drive, and safely move "
            "the Mac copies into a Duplicates folder on the Mac.\n\n"
            "Runs in DRY-RUN preview mode by default. Pass --execute to move files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    # Discovery / utility actions
    parser.add_argument(
        "--list-volumes",
        action="store_true",
        help="List connected external drives under /Volumes and exit.",
    )
    parser.add_argument(
        "--undo",
        type=Path,
        metavar="MANIFEST_JSON",
        help="Restore files moved in a previous run using its manifest JSON file.",
    )
    parser.add_argument(
        "--remove-photos-copies",
        action="store_true",
        help="With --undo, also delete exported copies from Photos_Library_Duplicates/.",
    )

    # Source & destination paths
    parser.add_argument(
        "-e",
        "--external",
        type=Path,
        action="append",
        dest="external_dirs",
        metavar="PATH",
        help="Path to the external hard drive (or a folder on it). Repeatable.",
    )
    parser.add_argument(
        "-m",
        "--mac-dir",
        type=Path,
        action="append",
        dest="mac_dirs",
        metavar="PATH",
        help=(
            "Regular folder on the Mac to check for duplicates (e.g. ~/Pictures, ~/Movies). "
            "Repeatable. (Defaults to ~/Pictures if neither --mac-dir nor --include-photos is given.)"
        ),
    )
    parser.add_argument(
        "--within",
        type=Path,
        action="append",
        dest="within_dirs",
        metavar="PATH",
        help=(
            "Find duplicates INSIDE this drive or folder itself (e.g. --within /Volumes/Photos), "
            "keeping 1 copy and moving extra copies to <PATH>/Duplicates (or --duplicates-dir). Repeatable."
        ),
    )
    parser.add_argument(
        "--within-photos",
        action="store_true",
        help=(
            f"Find duplicates INSIDE your Apple Photos library ({DEFAULT_PHOTOS_LIBRARY}) itself, "
            "keeping 1 original and copying/tagging extra copies in a Photos.app album."
        ),
    )
    parser.add_argument(
        "--keep",
        choices=("oldest", "shortest-path", "newest"),
        default="oldest",
        help=(
            "With --within / --within-photos, which copy to keep in place: 'oldest' (default, tie-breaks by "
            "shortest path), 'shortest-path', or 'newest'."
        ),
    )
    parser.add_argument(
        "-d",
        "--duplicates-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            f"Duplicate folder to create (default: {DEFAULT_DUPLICATES_DIR} for Mac vs. drive, "
            "or <PATH>/Duplicates when using --within)."
        ),
    )
    parser.add_argument(
        "--media-type",
        choices=("all", "images", "videos"),
        default="all",
        help="Which media types to scan: 'all' (images + videos, default), 'images', or 'videos'.",
    )

    # Apple Photos options
    parser.add_argument(
        "--include-photos",
        action="store_true",
        help=f"Also scan Apple Photos library ({DEFAULT_PHOTOS_LIBRARY}).",
    )
    parser.add_argument(
        "--photos-library",
        type=Path,
        default=None,
        metavar="PATH",
        help="Custom path to a .photoslibrary bundle (implies --include-photos).",
    )
    parser.add_argument(
        "--photos-album",
        default=None,
        help=(
            f"Album name in Photos.app for matched Apple Photos duplicates "
            f"(default: '{DEFAULT_PHOTOS_ALBUM}', or '{DEFAULT_WITHIN_PHOTOS_ALBUM}' with --within-photos)."
        ),
    )
    parser.add_argument(
        "--no-photos-album",
        action="store_true",
        help="Copy matched Apple Photos originals into the duplicates folder without calling Photos.app.",
    )

    # Detection options
    parser.add_argument(
        "--visual",
        action="store_true",
        help=(
            "Also detect visually similar / re-compressed duplicates using 64-bit perceptual dHash "
            "(single-frame for images, 3-frame + duration for videos)."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=6,
        help="Max Hamming distance (0-64) for --visual matches (default: 6; lower = stricter).",
    )

    # Execution & reporting
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually move Mac folder duplicates and export/tag Apple Photos duplicates. Without this flag, runs as a safe dry-run.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent worker threads for hashing (default: 4).",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        metavar="SQLITE_PATH",
        help=f"SQLite hash cache path to speed up repeated scans (default: {DEFAULT_CACHE_PATH}).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent hash caching.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write a detailed JSON manifest/report to this path.",
    )
    parser.add_argument(
        "--report-csv",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write a CSV spreadsheet report of all duplicate matches.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce progress output.",
    )
    return parser


def _print_summary(summary: ScanSummary, manifest_path: Path | None, csv_path: Path | None) -> None:
    mode_label = "DRY RUN (no files were moved)" if summary.dry_run else "EXECUTED"
    total_matches = summary.exact_matches_found + summary.visual_matches_found
    image_matches = sum(1 for r in summary.records if r.media_kind == "image")
    video_matches = sum(1 for r in summary.records if r.media_kind == "video")
    is_within = summary.mode == "within"

    print("\n" + "=" * 68)
    scope_tag = f"within | keep={summary.keep_strategy}" if is_within else summary.media_filter
    if is_within:
        scope_tag = f"within | {summary.media_filter} | keep={summary.keep_strategy}"
    print(f"Duplicate Media Scan Summary  [{mode_label} | {scope_tag}]")
    print("=" * 68)
    if is_within:
        if summary.external_roots:
            print(
                f"Target folder(s) scanned      : {summary.external_images_scanned} image(s), "
                f"{summary.external_videos_scanned} video(s)"
            )
        if summary.photos_library:
            extra = (
                f" ({summary.photos_library_cloud_only_skipped} iCloud-only skipped)"
                if summary.photos_library_cloud_only_skipped
                else ""
            )
            print(
                f"Apple Photos scanned          : {summary.photos_library_images_scanned} image(s), "
                f"{summary.photos_library_videos_scanned} video(s){extra}"
            )
    else:
        print(
            f"External drive scanned        : {summary.external_images_scanned} image(s), "
            f"{summary.external_videos_scanned} video(s)"
        )
        print(
            f"Mac folders scanned           : {summary.mac_folder_images_scanned} image(s), "
            f"{summary.mac_folder_videos_scanned} video(s)"
        )
        if summary.photos_library:
            extra = (
                f" ({summary.photos_library_cloud_only_skipped} iCloud-only skipped)"
                if summary.photos_library_cloud_only_skipped
                else ""
            )
            print(
                f"Apple Photos scanned          : {summary.photos_library_images_scanned} image(s), "
                f"{summary.photos_library_videos_scanned} video(s){extra}"
            )
    print("-" * 68)
    print(f"Exact duplicates found        : {summary.exact_matches_found}")
    if summary.visual_mode:
        print(
            f"Visual duplicates found       : {summary.visual_matches_found} "
            f"(threshold <= {summary.visual_threshold})"
        )
    dup_label = "Total extra duplicates found" if is_within else "Total Mac duplicates found"
    space_label = "Disk space in duplicates" if is_within else "Mac disk space in duplicates"
    print(
        f"{dup_label:<30}: {total_matches} "
        f"({image_matches} image(s), {video_matches} video(s))"
    )
    print(f"{space_label:<30}: {_format_bytes(summary.bytes_reclaimable)}")
    print(f"Duplicates folder             : {summary.duplicates_dir}")

    if not summary.dry_run:
        print("-" * 68)
        moved_label = "Duplicate files moved" if is_within else "Mac folder files moved"
        print(f"{moved_label:<30}: {summary.files_moved}")
        if summary.photos_library:
            print(f"Apple Photos copies saved     : {summary.photos_copied_to_duplicates}")
            if summary.photos_album_name:
                print(
                    f"Apple Photos added to album   : {summary.photos_added_to_album} "
                    f"(album: '{summary.photos_album_name}')"
                )
    elif total_matches > 0:
        print("-" * 68)
        sample = summary.records[:10]
        print(f"Preview of planned actions (showing {len(sample)} of {len(summary.records)}):")
        for rec in sample:
            tag = (
                f"{rec.media_kind} | {rec.match_kind}"
                if rec.hamming_distance is None
                else f"{rec.media_kind} | {rec.match_kind}, dist={rec.hamming_distance}"
            )
            print(f"  [{rec.action} | {tag}]")
            if is_within:
                print(f"    Keep : {rec.external_match_path}")
                print(f"    Move : {rec.source_path}")
                print(f"    Dest : {rec.destination_path}")
            else:
                print(f"    Mac  : {rec.source_path}")
                print(f"    Drive: {rec.external_match_path}")
                print(f"    Dest : {rec.destination_path}")
        if len(summary.records) > len(sample):
            print(f"  ... and {len(summary.records) - len(sample)} more.")
        print("\nRun again with --execute to apply these changes.")

    if not summary.dry_run and summary.photos_copied_to_duplicates > 0:
        print("-" * 68)
        print("Apple Photos Safety Note:")
        print(
            "  Originals inside your .photoslibrary were NEVER moved directly (to protect\n"
            "  the Apple Photos database). Copies were placed in:\n"
            f"    {Path(summary.duplicates_dir) / 'Photos_Library_Duplicates'}"
        )
        if summary.photos_added_to_album > 0 and summary.photos_album_name:
            print(
                f"  To remove them from Apple Photos safely, open Photos.app -> Albums ->\n"
                f"  '{summary.photos_album_name}', select all (Cmd+A), right-click ->\n"
                "  'Delete X Items' (not 'Remove from Album'), and confirm."
            )

    if manifest_path:
        print(f"\nManifest JSON saved to        : {manifest_path}")
        if not summary.dry_run and summary.files_moved > 0:
            print(
                f"To undo moved files, run      : "
                f"python3 find_duplicates.py --undo \"{manifest_path}\" --execute"
            )
    if csv_path:
        print(f"CSV report saved to           : {csv_path}")

    if summary.errors:
        print("-" * 68)
        print(f"Warnings / Errors ({len(summary.errors)}):")
        for err in summary.errors[:10]:
            print(f"  - {err}")
        if len(summary.errors) > 10:
            print(f"  ... and {len(summary.errors) - 10} more (see JSON manifest).")
    print("=" * 68)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_volumes:
        volumes = list_external_volumes()
        if not volumes:
            print("No external volumes detected under /Volumes.")
            return 0
        print("Connected external volumes:")
        for vol in volumes:
            print(f"  {vol}")
        return 0

    if args.undo is not None:
        dry_run_undo = not args.execute
        result = undo_from_manifest(
            args.undo,
            dry_run=dry_run_undo,
            remove_photos_copies=args.remove_photos_copies,
        )
        prefix = "[DRY RUN] Would restore" if dry_run_undo else "Restored"
        print(f"{prefix} {result['restored']} moved file(s).")
        if args.remove_photos_copies:
            verb = "Would remove" if dry_run_undo else "Removed"
            print(f"{verb} {result['photos_copies_removed']} exported Apple Photos copy(ies).")
        if dry_run_undo and (result["restored"] or result["photos_copies_removed"]):
            print("Pass --execute with --undo to actually restore the files.")
        errs = result["errors"]
        if isinstance(errs, list) and errs:
            print(f"Errors ({len(errs)}):")
            for err in errs:
                print(f"  - {err}")
            return 1
        return 0

    if args.visual:
        if args.media_type in ("all", "images") and not (HAS_PILLOW or HAS_SIPS):
            print(
                "Visual image mode requires Pillow (`pip install Pillow pillow-heif`) or macOS `sips`.",
                file=sys.stderr,
            )
            return 2
        if args.media_type in ("all", "videos") and not has_video_visual_backend():
            print(
                "Visual video mode requires macOS AVFoundation (`clang`), `ffmpeg`, or `qlmanage`.",
                file=sys.stderr,
            )
            return 2

    if not (0 <= args.threshold <= 64):
        print("--threshold must be between 0 and 64.", file=sys.stderr)
        return 2

    def _progress(msg: str) -> None:
        if not args.quiet:
            print(f"[*] {msg}", flush=True)

    if args.visual and not args.quiet:
        if args.media_type in ("all", "images"):
            img_backend = "Pillow" if HAS_PILLOW else "macOS sips (zero-dependency fallback)"
            print(f"[*] Visual image hashing backend: {img_backend}", flush=True)
        if args.media_type in ("all", "videos"):
            print(f"[*] Visual video hashing backend: {describe_video_visual_backend()}", flush=True)

    cache_path = None if args.no_cache else args.cache.expanduser()

    # Mode 1: Self-deduplication within a drive/folder and/or Apple Photos (--within / --within-photos)
    if args.within_dirs or args.within_photos:
        if args.external_dirs or args.mac_dirs:
            print(
                "--within / --within-photos cannot be combined with --external or --mac-dir.",
                file=sys.stderr,
            )
            return 2

        photos_library: Path | None = None
        if args.photos_library is not None:
            photos_library = args.photos_library
        elif args.within_photos or args.include_photos:
            photos_library = DEFAULT_PHOTOS_LIBRARY

        within_targets: list[Path] = args.within_dirs or []
        if args.duplicates_dir is not None:
            duplicates_dir = args.duplicates_dir
        elif within_targets:
            duplicates_dir = within_targets[0].expanduser() / "Duplicates"
        else:
            duplicates_dir = DEFAULT_DUPLICATES_DIR

        photos_album = args.photos_album or DEFAULT_WITHIN_PHOTOS_ALBUM

        try:
            summary = run_within_deduplication(
                target_dirs=within_targets,
                duplicates_dir=duplicates_dir,
                photos_library=photos_library,
                photos_album=photos_album,
                add_photos_album=not args.no_photos_album,
                media_filter=args.media_type,
                keep_strategy=args.keep,
                dry_run=not args.execute,
                visual_mode=args.visual,
                visual_threshold=args.threshold,
                workers=max(1, args.workers),
                cache_path=cache_path,
                progress=_progress,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        # Mode 2: Cross-drive deduplication (Mac folders / Apple Photos vs External Drive)
        external_dirs: list[Path] = args.external_dirs or []
        if not external_dirs:
            detected = list_external_volumes()
            if len(detected) == 1:
                external_dirs = detected
                if not args.quiet:
                    print(f"Auto-detected external drive: {detected[0]}")
            elif len(detected) > 1:
                print(
                    "Multiple external drives detected. Please specify which one with --external:\n"
                    + "\n".join(f"  --external \"{v}\"" for v in detected),
                    file=sys.stderr,
                )
                return 2
            else:
                print(
                    "No external drive specified and none auto-detected under /Volumes.\n"
                    "Connect your hard drive or pass --external /Volumes/YourDriveName "
                    "(or --within /Volumes/YourDriveName or --within-photos).",
                    file=sys.stderr,
                )
                return 2

        photos_library: Path | None = None
        if args.photos_library is not None:
            photos_library = args.photos_library
        elif args.include_photos:
            photos_library = DEFAULT_PHOTOS_LIBRARY

        mac_dirs: list[Path] = args.mac_dirs or []
        if not mac_dirs and photos_library is None:
            mac_dirs = [Path("~/Pictures")]
            if not args.quiet:
                print(f"Defaulting --mac-dir to {mac_dirs[0]}")

        duplicates_dir = args.duplicates_dir if args.duplicates_dir is not None else DEFAULT_DUPLICATES_DIR
        photos_album = args.photos_album or DEFAULT_PHOTOS_ALBUM

        try:
            summary = run_deduplication(
                external_dirs=external_dirs,
                mac_dirs=mac_dirs,
                duplicates_dir=duplicates_dir,
                photos_library=photos_library,
                media_filter=args.media_type,
                dry_run=not args.execute,
                visual_mode=args.visual,
                visual_threshold=args.threshold,
                photos_album=photos_album,
                add_photos_album=not args.no_photos_album,
                workers=max(1, args.workers),
                cache_path=cache_path,
                progress=_progress,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    manifest_path: Path | None = None
    if args.report_json is not None:
        manifest_path = write_manifest_json(summary, args.report_json)
    elif args.execute and summary.records:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        manifest_path = write_manifest_json(
            summary,
            Path(summary.duplicates_dir) / f"manifest_{stamp}.json",
        )

    csv_path: Path | None = None
    if args.report_csv is not None:
        csv_path = write_report_csv(summary, args.report_csv)

    _print_summary(summary, manifest_path, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
