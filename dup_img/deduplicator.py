"""Core duplicate detection, safe file moving, reporting, and undo logic for images & videos."""

from __future__ import annotations

import bisect
import csv
import json
import os
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .hasher import (
    BKTree,
    HashCache,
    compute_dhash,
    compute_partial_hash,
    compute_sha256,
    format_dhash,
)
from .models import (
    ActionRecord,
    DuplicateMatch,
    ImageEntry,
    KeepStrategy,
    MediaFilter,
    ScanSummary,
)
from .photos_library import (
    DEFAULT_PHOTOS_ALBUM,
    add_photos_to_album,
    scan_photos_library,
)
from .scanner import (
    DEFAULT_IMAGE_EXTENSIONS,
    DEFAULT_VIDEO_EXTENSIONS,
    is_subpath,
    scan_directory,
)
from .video_hasher import (
    VideoFingerprint,
    compute_video_fingerprint,
    is_duration_compatible,
    probe_mp4_duration,
    video_fingerprint_distance,
)

ProgressCallback = Callable[[str], None]


def _default_progress(_msg: str) -> None:
    pass


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _format_eta(elapsed_sec: float, completed: int, total: int) -> str:
    if completed <= 0 or elapsed_sec <= 0.05:
        return ""
    rate = completed / elapsed_sec
    remaining = max(0, total - completed)
    eta_sec = int(remaining / rate)
    if eta_sec >= 3600:
        h, rem = divmod(eta_sec, 3600)
        m = rem // 60
        eta_str = f"{h}h {m}m"
    elif eta_sec >= 60:
        m, s = divmod(eta_sec, 60)
        eta_str = f"{m}m {s}s"
    else:
        eta_str = f"{eta_sec}s"
    return f" ({completed * 100 // total}%, {rate:.1f}/s, ETA {eta_str})"


def _format_byte_eta(elapsed_sec: float, bytes_done: int, bytes_total: int) -> str:
    if bytes_done <= 0 or bytes_total <= 0 or elapsed_sec <= 0.05:
        return ""
    mb_per_sec = (bytes_done / (1024 * 1024)) / elapsed_sec
    remaining = max(0, bytes_total - bytes_done)
    eta_sec = int(remaining / (bytes_done / elapsed_sec))
    if eta_sec >= 3600:
        h, rem = divmod(eta_sec, 3600)
        m = rem // 60
        eta_str = f"{h}h {m}m"
    elif eta_sec >= 60:
        m, s = divmod(eta_sec, 60)
        eta_str = f"{m}m {s}s"
    else:
        eta_str = f"{eta_sec}s"
    pct = min(100, int(bytes_done * 100 / bytes_total))
    return (
        f" ({pct}%, {_format_size(bytes_done)}/{_format_size(bytes_total)}, "
        f"{mb_per_sec:.1f} MB/s, ETA {eta_str})"
    )


def _sanitize_filename(name: str) -> str:
    """Remove any directory separators or null bytes from an original filename."""
    cleaned = name.replace("/", "_").replace("\\", "_").replace("\x00", "").strip()
    return cleaned or "media"


def _unique_destination(base_path: Path, reserved: set[Path]) -> Path:
    """Return a non-colliding destination path, appending _dupN if needed."""
    candidate = base_path
    counter = 1
    while candidate in reserved or candidate.exists():
        candidate = base_path.with_name(f"{base_path.stem}_dup{counter}{base_path.suffix}")
        counter += 1
    reserved.add(candidate)
    return candidate


def _plan_destination_path(
    entry: ImageEntry,
    duplicates_dir: Path,
    multiple_mac_roots: bool,
    reserved: set[Path],
) -> Path:
    """Compute a safe destination path inside `duplicates_dir`."""
    if entry.source_kind == "photos_library":
        orig_name = _sanitize_filename(entry.original_filename or entry.path.name)
        orig_path = Path(orig_name)
        stem = orig_path.stem
        suffix = orig_path.suffix or entry.path.suffix
        if entry.photos_uuid:
            short_uuid = re.sub(r"[^0-9A-Za-z]", "", entry.photos_uuid)[:8]
            filename = f"{stem}_{short_uuid}{suffix}"
        else:
            filename = f"{stem}{suffix}"
        base = duplicates_dir / "Photos_Library_Duplicates" / filename
        return _unique_destination(base, reserved)

    try:
        rel = entry.path.relative_to(entry.root_dir)
    except ValueError:
        rel = Path(entry.path.name)

    if multiple_mac_roots:
        base = duplicates_dir / entry.root_dir.name / rel
    else:
        base = duplicates_dir / rel
    return _unique_destination(base, reserved)


def _compute_partial_hashes(
    entries: list[ImageEntry],
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
    label: str = "",
) -> dict[ImageEntry, str]:
    results: dict[ImageEntry, str] = {}
    if not entries:
        return results

    total = len(entries)
    completed = 0
    started = time.monotonic()
    last_report = started
    max_workers = max(1, workers)
    pending_cap = max_workers * 8

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        it = iter(entries)
        in_flight: dict[Any, ImageEntry] = {}

        def _submit_more() -> None:
            while len(in_flight) < pending_cap:
                try:
                    entry = next(it)
                except StopIteration:
                    break
                in_flight[pool.submit(compute_partial_hash, entry.path, entry.size)] = entry

        _submit_more()
        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                entry = in_flight.pop(future)
                completed += 1
                try:
                    results[entry] = future.result()
                except OSError as exc:
                    errors.append(f"Failed partial hash for {entry.path}: {exc}")
            _submit_more()
            now = time.monotonic()
            if completed == total or now - last_report >= 2.0:
                last_report = now
                suffix = f" ({label})" if label else ""
                progress(
                    f"Partial hash{suffix}: {completed:,}/{total:,}"
                    f"{_format_eta(now - started, completed, total)}"
                )
    return results


def _compute_sha256_batch(
    entries: list[ImageEntry],
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
    label: str = "",
) -> dict[ImageEntry, str]:
    results: dict[ImageEntry, str] = {}
    to_compute: list[ImageEntry] = []

    # Bulk-load cache once (avoids tens of thousands of per-file SQLite + path.resolve syscalls!).
    cached_map = cache.load_sha256_map()
    for entry in entries:
        hit = cached_map.get(str(entry.path))
        if hit is not None and hit[0] == entry.size and hit[1] == entry.mtime_ns:
            results[entry] = hit[2]
        else:
            to_compute.append(entry)

    if not to_compute:
        return results

    # Process smaller files first so progress begins immediately and doesn't stall on huge videos.
    to_compute.sort(key=lambda e: e.size)

    total = len(to_compute)
    total_bytes = sum(e.size for e in to_compute)
    cached_count = len(results)
    suffix = f" ({label})" if label else ""
    if cached_count:
        progress(
            f"SHA-256{suffix}: {cached_count:,} cached, hashing {total:,} remaining "
            f"({_format_size(total_bytes)})..."
        )
    else:
        progress(f"SHA-256{suffix}: hashing {total:,} file(s) ({_format_size(total_bytes)})...")

    completed = 0
    bytes_done = 0
    started = time.monotonic()
    last_report = started
    max_workers = max(1, workers)
    pending_cap = max_workers * 4

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        it = iter(to_compute)
        in_flight: dict[Any, ImageEntry] = {}

        def _submit_more() -> None:
            while len(in_flight) < pending_cap:
                try:
                    entry = next(it)
                except StopIteration:
                    break
                in_flight[pool.submit(compute_sha256, entry.path)] = entry

        _submit_more()
        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                entry = in_flight.pop(future)
                completed += 1
                bytes_done += entry.size
                try:
                    digest = future.result()
                    results[entry] = digest
                    cache.set_sha256(entry.path, entry.size, entry.mtime_ns, digest)
                except OSError as exc:
                    errors.append(f"Failed SHA-256 for {entry.path}: {exc}")
                if completed % 100 == 0:
                    cache.commit()
            _submit_more()
            now = time.monotonic()
            if completed == total or now - last_report >= 2.0:
                last_report = now
                progress(
                    f"SHA-256{suffix}: {completed:,}/{total:,}"
                    f"{_format_byte_eta(now - started, bytes_done, total_bytes)}"
                )

    cache.commit()
    return results


def _compute_dhash_batch(
    entries: list[ImageEntry],
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback,
    label: str,
) -> dict[ImageEntry, int]:
    results: dict[ImageEntry, int] = {}
    to_compute: list[ImageEntry] = []

    for entry in entries:
        cached = cache.get_dhash(entry.path, entry.size, entry.mtime_ns)
        if cached is not None:
            results[entry] = cached
        else:
            to_compute.append(entry)

    if not to_compute:
        return results

    total = len(to_compute)
    completed = 0
    started = time.monotonic()
    last_report = started
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(compute_dhash, entry.path): entry
            for entry in to_compute
        }
        for future in as_completed(future_map):
            entry = future_map[future]
            completed += 1
            try:
                val = future.result()
                results[entry] = val
                cache.set_dhash(entry.path, entry.size, entry.mtime_ns, val)
            except Exception as exc:
                errors.append(f"Failed visual hash for {entry.path}: {exc}")
            if completed % 50 == 0:
                cache.commit()
            now = time.monotonic()
            if completed == total or now - last_report >= 2.0:
                last_report = now
                progress(
                    f"Visual image hashes ({label}): {completed}/{total}"
                    f"{_format_eta(now - started, completed, total)}"
                )

    cache.commit()
    return results


def _compute_video_fp_batch(
    entries: list[ImageEntry],
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback,
    label: str,
) -> dict[ImageEntry, VideoFingerprint]:
    results: dict[ImageEntry, VideoFingerprint] = {}
    to_compute: list[ImageEntry] = []

    for entry in entries:
        cached = cache.get_video_fp(entry.path, entry.size, entry.mtime_ns)
        if cached is not None:
            try:
                results[entry] = VideoFingerprint.deserialize(cached)
                continue
            except ValueError:
                pass
        to_compute.append(entry)

    if not to_compute:
        return results

    total = len(to_compute)
    completed = 0
    started = time.monotonic()
    last_report = started
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(compute_video_fingerprint, entry.path): entry
            for entry in to_compute
        }
        for future in as_completed(future_map):
            entry = future_map[future]
            completed += 1
            try:
                fp = future.result()
                results[entry] = fp
                cache.set_video_fp(entry.path, entry.size, entry.mtime_ns, fp.serialize())
            except Exception as exc:
                errors.append(f"Failed visual video hash for {entry.path}: {exc}")
            if completed % 25 == 0:
                cache.commit()
            now = time.monotonic()
            if completed == total or now - last_report >= 2.0:
                last_report = now
                progress(
                    f"Visual video fingerprints ({label}): {completed}/{total}"
                    f"{_format_eta(now - started, completed, total)}"
                )

    cache.commit()
    return results


def find_exact_duplicates(
    external_items: list[ImageEntry],
    mac_items: list[ImageEntry],
    *,
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
) -> list[DuplicateMatch]:
    """Find Mac media files that have an exact byte-for-byte match on the external drive."""
    ext_by_size: dict[int, list[ImageEntry]] = defaultdict(list)
    for item in external_items:
        ext_by_size[item.size].append(item)

    mac_by_size: dict[int, list[ImageEntry]] = defaultdict(list)
    for item in mac_items:
        mac_by_size[item.size].append(item)

    common_sizes = set(ext_by_size) & set(mac_by_size)
    if not common_sizes:
        return []

    ext_size_candidates = [item for sz in common_sizes for item in ext_by_size[sz]]
    mac_size_candidates = [item for sz in common_sizes for item in mac_by_size[sz]]
    progress(
        f"Exact pre-filter: {len(mac_size_candidates)} Mac file(s) share a file size "
        f"with {len(ext_size_candidates)} external file(s)"
    )

    ext_partials = _compute_partial_hashes(ext_size_candidates, workers, errors, progress, "external drive")
    mac_partials = _compute_partial_hashes(mac_size_candidates, workers, errors, progress, "Mac")

    ext_by_partial: dict[str, list[ImageEntry]] = defaultdict(list)
    for item, phash in ext_partials.items():
        ext_by_partial[phash].append(item)

    mac_by_partial: dict[str, list[ImageEntry]] = defaultdict(list)
    for item, phash in mac_partials.items():
        mac_by_partial[phash].append(item)

    common_partials = set(ext_by_partial) & set(mac_by_partial)
    if not common_partials:
        return []

    ext_full_candidates = [item for ph in common_partials for item in ext_by_partial[ph]]
    mac_full_candidates = [item for ph in common_partials for item in mac_by_partial[ph]]
    progress(
        f"Verifying SHA-256 on {len(mac_full_candidates)} Mac candidate(s) and "
        f"{len(ext_full_candidates)} external candidate(s)..."
    )

    ext_hashes = _compute_sha256_batch(
        ext_full_candidates, cache, workers, errors, progress, "external drive"
    )
    mac_hashes = _compute_sha256_batch(
        mac_full_candidates, cache, workers, errors, progress, "Mac"
    )

    ext_by_sha: dict[str, ImageEntry] = {}
    for item, digest in ext_hashes.items():
        ext_by_sha.setdefault(digest, item)

    matches: list[DuplicateMatch] = []
    for mac_item, digest in mac_hashes.items():
        ext_item = ext_by_sha.get(digest)
        if ext_item is not None:
            matches.append(
                DuplicateMatch(
                    mac_image=mac_item,
                    external_image=ext_item,
                    match_kind="exact",
                    sha256=digest,
                )
            )
    return matches


def find_visual_duplicates(
    external_images: list[ImageEntry],
    unmatched_mac_images: list[ImageEntry],
    *,
    threshold: int,
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
) -> list[DuplicateMatch]:
    """Find visually similar Mac images against the external drive using 64-bit dHash."""
    if not external_images or not unmatched_mac_images:
        return []

    ext_dhashes = _compute_dhash_batch(
        external_images, cache, workers, errors, progress, "external drive"
    )
    if not ext_dhashes:
        return []

    tree: BKTree[ImageEntry] = BKTree()
    for img, dhash_val in ext_dhashes.items():
        tree.add(dhash_val, img)

    mac_dhashes = _compute_dhash_batch(
        unmatched_mac_images, cache, workers, errors, progress, "Mac"
    )

    matches: list[DuplicateMatch] = []
    for mac_img, dhash_val in mac_dhashes.items():
        hits = tree.search(dhash_val, threshold)
        if hits:
            best_dist, best_ext = hits[0]
            matches.append(
                DuplicateMatch(
                    mac_image=mac_img,
                    external_image=best_ext,
                    match_kind="visual",
                    dhash=format_dhash(dhash_val),
                    hamming_distance=best_dist,
                )
            )
    return matches


def _matches_any_duration(dur: float, sorted_targets: list[float]) -> bool:
    """Return True if `dur` is duration-compatible with any value in `sorted_targets`."""
    idx = bisect.bisect_left(sorted_targets, dur)
    if idx < len(sorted_targets) and is_duration_compatible(dur, sorted_targets[idx]):
        return True
    if idx > 0 and is_duration_compatible(dur, sorted_targets[idx - 1]):
        return True
    return False


def _filter_external_videos_by_duration(
    external_videos: list[ImageEntry],
    sorted_mac_durations: list[float],
    cache: HashCache,
    workers: int,
    progress: ProgressCallback,
) -> list[ImageEntry]:
    """Skip decoding external videos whose MP4/MOV header duration cannot match any Mac video."""
    if not sorted_mac_durations:
        return external_videos

    kept: list[ImageEntry] = []
    to_probe: list[ImageEntry] = []
    skipped = 0

    for vid in external_videos:
        cached = cache.get_video_fp(vid.path, vid.size, vid.mtime_ns)
        if cached is not None:
            try:
                fp = VideoFingerprint.deserialize(cached)
                if fp.duration_sec is None or fp.duration_sec <= 0:
                    kept.append(vid)
                elif _matches_any_duration(fp.duration_sec, sorted_mac_durations):
                    kept.append(vid)
                else:
                    skipped += 1
                continue
            except ValueError:
                pass
        to_probe.append(vid)

    if to_probe:
        total = len(to_probe)
        checked = 0
        started = time.monotonic()
        last_report = started
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            future_map = {pool.submit(probe_mp4_duration, vid.path): vid for vid in to_probe}
            for future in as_completed(future_map):
                vid = future_map[future]
                checked += 1
                try:
                    dur = future.result()
                except Exception:
                    dur = None
                if dur is None or dur <= 0 or _matches_any_duration(dur, sorted_mac_durations):
                    kept.append(vid)
                else:
                    skipped += 1
                now = time.monotonic()
                if checked == total or now - last_report >= 2.0:
                    last_report = now
                    progress(
                        f"Video duration pre-filter (external drive): {checked}/{total} checked, "
                        f"{skipped:,} skipped{_format_eta(now - started, checked, total)}"
                    )

    if skipped > 0:
        progress(
            f"Duration pre-filter skipped {skipped:,}/{len(external_videos):,} external video(s); "
            f"fingerprinting {len(kept):,} candidate(s)."
        )
    return kept


def find_visual_video_duplicates(
    external_videos: list[ImageEntry],
    unmatched_mac_videos: list[ImageEntry],
    *,
    threshold: int,
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
) -> list[DuplicateMatch]:
    """Find visually similar Mac videos using multi-frame dHash + duration pre-filter."""
    if not external_videos or not unmatched_mac_videos:
        return []

    # 1. Hash the (typically much smaller) Mac video set FIRST on fast internal storage.
    mac_fps = _compute_video_fp_batch(
        unmatched_mac_videos, cache, workers, errors, progress, "Mac"
    )
    if not mac_fps:
        return []

    # 2. If all Mac videos have known durations, skip external videos with incompatible durations
    #    using a fast pure-Python MP4/MOV header read (no frame decoding!).
    all_mac_have_dur = all(
        fp.duration_sec is not None and fp.duration_sec > 0 for fp in mac_fps.values()
    )
    candidate_external = external_videos
    if all_mac_have_dur and len(external_videos) > 20:
        sorted_mac_durs = sorted(
            fp.duration_sec for fp in mac_fps.values() if fp.duration_sec is not None
        )
        candidate_external = _filter_external_videos_by_duration(
            external_videos, sorted_mac_durs, cache, workers, progress
        )
        if not candidate_external:
            return []

    # 3. Fingerprint only the duration-compatible external video candidates.
    ext_fps = _compute_video_fp_batch(
        candidate_external, cache, workers, errors, progress, "external drive"
    )
    if not ext_fps:
        return []

    tree: BKTree[tuple[ImageEntry, VideoFingerprint]] = BKTree()
    for vid, fp in ext_fps.items():
        tree.add(fp.center_hash, (vid, fp))

    # Use a wider single-frame radius on the center frame BK-tree, then verify all frames + duration.
    candidate_radius = min(64, max(threshold * 2, threshold + 8))
    matches: list[DuplicateMatch] = []
    for mac_vid, mac_fp in mac_fps.items():
        candidates = tree.search(mac_fp.center_hash, candidate_radius)
        best_dist: int | None = None
        best_ext: ImageEntry | None = None
        for _center_dist, (ext_vid, ext_fp) in candidates:
            dist = video_fingerprint_distance(mac_fp, ext_fp)
            if dist is not None and dist <= threshold:
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_ext = ext_vid
        if best_ext is not None and best_dist is not None:
            matches.append(
                DuplicateMatch(
                    mac_image=mac_vid,
                    external_image=best_ext,
                    match_kind="visual",
                    dhash=mac_fp.serialize(),
                    hamming_distance=best_dist,
                )
            )
    return matches


def run_deduplication(
    *,
    external_dirs: list[Path],
    mac_dirs: list[Path],
    duplicates_dir: Path,
    photos_library: Path | None = None,
    media_filter: MediaFilter = "all",
    dry_run: bool = True,
    visual_mode: bool = False,
    visual_threshold: int = 6,
    photos_album: str = DEFAULT_PHOTOS_ALBUM,
    add_photos_album: bool = True,
    workers: int = 4,
    cache_path: Path | None = None,
    extensions: frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
    video_extensions: frozenset[str] = DEFAULT_VIDEO_EXTENSIONS,
    progress: ProgressCallback = _default_progress,
) -> ScanSummary:
    """Scan external drive + Mac sources for images/videos, find duplicates, and move/organize them."""
    if not external_dirs:
        raise ValueError("At least one external drive directory (--external) is required.")
    if not mac_dirs and photos_library is None:
        raise ValueError(
            "Provide at least one Mac folder (--mac-dir) or enable Apple Photos (--include-photos)."
        )

    resolved_external = [p.expanduser().resolve() for p in external_dirs]
    resolved_mac = [p.expanduser().resolve() for p in mac_dirs]
    resolved_dups = duplicates_dir.expanduser().resolve()
    resolved_photos = photos_library.expanduser().resolve() if photos_library else None

    # Guard against pointing external and Mac to the same folder (would flag everything!).
    for ext_root in resolved_external:
        for mac_root in resolved_mac:
            if ext_root == mac_root or is_subpath(ext_root, mac_root) or is_subpath(mac_root, ext_root):
                raise ValueError(
                    f"External path ({ext_root}) and Mac path ({mac_root}) overlap. "
                    "Please point --external to the external drive and --mac-dir to folders on your Mac."
                )

    summary = ScanSummary(
        dry_run=dry_run,
        external_roots=[str(p) for p in resolved_external],
        mac_roots=[str(p) for p in resolved_mac],
        photos_library=str(resolved_photos) if resolved_photos else None,
        duplicates_dir=str(resolved_dups),
        visual_mode=visual_mode,
        visual_threshold=visual_threshold,
        media_filter=media_filter,
        photos_album_name=photos_album if (resolved_photos and add_photos_album) else None,
    )

    # 1. Scan external hard drive(s).
    external_items: list[ImageEntry] = []
    for ext_root in resolved_external:
        progress(f"Scanning external drive: {ext_root}")
        external_items.extend(
            scan_directory(
                ext_root,
                "external",
                exclude_paths=[resolved_dups],
                media_filter=media_filter,
                extensions=extensions,
                video_extensions=video_extensions,
                errors=summary.errors,
                progress=progress,
            )
        )
    summary.external_images_scanned = sum(1 for x in external_items if x.media_kind == "image")
    summary.external_videos_scanned = sum(1 for x in external_items if x.media_kind == "video")
    progress(
        f"Found {summary.external_images_scanned} image(s) and "
        f"{summary.external_videos_scanned} video(s) on external drive."
    )

    # 2. Scan regular Mac folders (excluding the duplicates folder itself!).
    mac_items: list[ImageEntry] = []
    for mac_root in resolved_mac:
        progress(f"Scanning Mac folder: {mac_root}")
        found = scan_directory(
            mac_root,
            "mac_folder",
            exclude_paths=[resolved_dups, *resolved_external],
            media_filter=media_filter,
            extensions=extensions,
            video_extensions=video_extensions,
            errors=summary.errors,
            progress=progress,
        )
        mac_items.extend(found)
        summary.mac_folder_images_scanned += sum(1 for x in found if x.media_kind == "image")
        summary.mac_folder_videos_scanned += sum(1 for x in found if x.media_kind == "video")

    # 3. Optionally scan Apple Photos library (read-only).
    if resolved_photos is not None:
        progress(f"Scanning Apple Photos library (read-only): {resolved_photos}")
        photos_result = scan_photos_library(
            resolved_photos,
            media_filter=media_filter,
            extensions=extensions,
            video_extensions=video_extensions,
        )
        mac_items.extend(photos_result.images)
        summary.photos_library_images_scanned = sum(
            1 for x in photos_result.images if x.media_kind == "image"
        )
        summary.photos_library_videos_scanned = sum(
            1 for x in photos_result.images if x.media_kind == "video"
        )
        summary.photos_library_cloud_only_skipped = photos_result.cloud_only_skipped
        summary.errors.extend(photos_result.warnings)
        progress(
            f"Found {summary.photos_library_images_scanned} local image(s) and "
            f"{summary.photos_library_videos_scanned} local video(s) in Apple Photos"
            + (
                f" ({photos_result.cloud_only_skipped} cloud-only skipped)"
                if photos_result.cloud_only_skipped
                else ""
            )
        )

    if not external_items or not mac_items:
        return summary

    # 4. Run exact (and optionally visual) matching.
    with HashCache(cache_path) as cache:
        exact_matches = find_exact_duplicates(
            external_items,
            mac_items,
            cache=cache,
            workers=workers,
            errors=summary.errors,
            progress=progress,
        )
        summary.exact_matches_found = len(exact_matches)

        matched_mac_paths = {m.mac_image.path for m in exact_matches}
        visual_matches: list[DuplicateMatch] = []
        if visual_mode:
            remaining_mac_images = [
                item
                for item in mac_items
                if item.media_kind == "image" and item.path not in matched_mac_paths
            ]
            ext_images = [item for item in external_items if item.media_kind == "image"]
            if remaining_mac_images and ext_images:
                progress(
                    f"Running visual image similarity search (threshold <= {visual_threshold}) "
                    f"on {len(remaining_mac_images)} remaining Mac image(s)..."
                )
                visual_matches.extend(
                    find_visual_duplicates(
                        ext_images,
                        remaining_mac_images,
                        threshold=visual_threshold,
                        cache=cache,
                        workers=workers,
                        errors=summary.errors,
                        progress=progress,
                    )
                )

            remaining_mac_videos = [
                item
                for item in mac_items
                if item.media_kind == "video" and item.path not in matched_mac_paths
            ]
            ext_videos = [item for item in external_items if item.media_kind == "video"]
            if remaining_mac_videos and ext_videos:
                progress(
                    f"Running visual video similarity search (threshold <= {visual_threshold}) "
                    f"on {len(remaining_mac_videos)} remaining Mac video(s)..."
                )
                visual_matches.extend(
                    find_visual_video_duplicates(
                        ext_videos,
                        remaining_mac_videos,
                        threshold=visual_threshold,
                        cache=cache,
                        workers=workers,
                        errors=summary.errors,
                        progress=progress,
                    )
                )

            summary.visual_matches_found = len(visual_matches)

    all_matches = sorted(
        [*exact_matches, *visual_matches],
        key=lambda m: (m.mac_image.source_kind, m.mac_image.media_kind, str(m.mac_image.path)),
    )
    if not all_matches:
        return summary

    # 5. Plan and optionally execute moves / Photos safe exports.
    if not dry_run:
        resolved_dups.mkdir(parents=True, exist_ok=True)

    reserved_dests: set[Path] = set()
    multiple_mac_roots = len(resolved_mac) > 1
    photos_records_for_album: list[ActionRecord] = []

    for match in all_matches:
        mac_img = match.mac_image
        ext_img = match.external_image
        dest = _plan_destination_path(mac_img, resolved_dups, multiple_mac_roots, reserved_dests)
        summary.bytes_reclaimable += mac_img.size

        if mac_img.source_kind == "mac_folder":
            record = ActionRecord(
                source_path=str(mac_img.path),
                destination_path=str(dest),
                external_match_path=str(ext_img.path),
                source_kind=mac_img.source_kind,
                match_kind=match.match_kind,
                action="move",
                file_size=mac_img.size,
                media_kind=mac_img.media_kind,
                sha256=match.sha256,
                dhash=match.dhash,
                hamming_distance=match.hamming_distance,
            )
            if not dry_run:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(mac_img.path), str(dest))
                    summary.files_moved += 1
                except OSError as exc:
                    record.error = str(exc)
                    record.action = "skipped"
                    summary.errors.append(f"Failed moving {mac_img.path} -> {dest}: {exc}")
            summary.records.append(record)
        else:
            # Apple Photos library: NEVER move out of .photoslibrary! Copy to duplicates dir
            # and add to a Photos.app album for safe user deletion.
            planned_action = "copy_and_album" if (add_photos_album and mac_img.photos_uuid) else "copy_only"
            record = ActionRecord(
                source_path=str(mac_img.path),
                destination_path=str(dest),
                external_match_path=str(ext_img.path),
                source_kind=mac_img.source_kind,
                match_kind=match.match_kind,
                action=planned_action,
                file_size=mac_img.size,
                media_kind=mac_img.media_kind,
                sha256=match.sha256,
                dhash=match.dhash,
                hamming_distance=match.hamming_distance,
                photos_uuid=mac_img.photos_uuid,
                original_filename=mac_img.original_filename,
            )
            if not dry_run:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(mac_img.path), str(dest))
                    summary.photos_copied_to_duplicates += 1
                    if planned_action == "copy_and_album":
                        photos_records_for_album.append(record)
                except OSError as exc:
                    record.error = str(exc)
                    record.action = "skipped"
                    summary.errors.append(
                        f"Failed copying Photos original {mac_img.path} -> {dest}: {exc}"
                    )
            summary.records.append(record)

    # 6. Add matched Apple Photos items (photos & videos) into a Photos.app album when executing.
    if not dry_run and photos_records_for_album:
        uuids = [r.photos_uuid for r in photos_records_for_album if r.photos_uuid]
        progress(
            f"Adding {len(uuids)} Apple Photos duplicate(s) to album '{photos_album}'..."
        )
        album_result = add_photos_to_album(uuids, album_name=photos_album)
        summary.photos_added_to_album = album_result.added
        if album_result.error:
            summary.photos_album_error = album_result.error
            summary.errors.append(album_result.error)
        else:
            for rec in photos_records_for_album:
                rec.added_to_photos_album = True

    return summary


def _keeper_sort_key(entry: ImageEntry, keep_strategy: KeepStrategy) -> tuple[object, ...]:
    """Deterministic ordering for choosing which single copy to keep in place."""
    path_str = str(entry.path)
    depth = len(entry.path.parts)
    length = len(path_str)
    if keep_strategy == "shortest-path":
        return (depth, length, entry.mtime_ns, path_str)
    if keep_strategy == "newest":
        return (-entry.mtime_ns, depth, length, path_str)
    # Default: "oldest" (tie-break by shallowest/shortest path)
    return (entry.mtime_ns, depth, length, path_str)


def find_internal_exact_duplicates(
    items: list[ImageEntry],
    *,
    keep_strategy: KeepStrategy = "oldest",
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
) -> list[DuplicateMatch]:
    """Find exact duplicate files within a single set of directories, keeping 1 copy per group."""
    by_size: dict[int, list[ImageEntry]] = defaultdict(list)
    for item in items:
        by_size[item.size].append(item)

    size_candidates = [item for group in by_size.values() if len(group) >= 2 for item in group]
    if not size_candidates:
        return []
    progress(
        f"Exact pre-filter: {len(size_candidates):,} file(s) share a file size with at least one other file"
    )

    partials = _compute_partial_hashes(size_candidates, workers, errors, progress, "within drive")
    by_partial: dict[str, list[ImageEntry]] = defaultdict(list)
    for item, phash in partials.items():
        by_partial[phash].append(item)

    full_candidates = [item for group in by_partial.values() if len(group) >= 2 for item in group]
    if not full_candidates:
        return []
    progress(f"Verifying SHA-256 on {len(full_candidates):,} candidate file(s)...")

    sha_map = _compute_sha256_batch(full_candidates, cache, workers, errors, progress, "within drive")
    by_sha: dict[str, list[ImageEntry]] = defaultdict(list)
    for item, digest in sha_map.items():
        by_sha[digest].append(item)

    matches: list[DuplicateMatch] = []
    for digest, group in by_sha.items():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda e: _keeper_sort_key(e, keep_strategy))
        keeper = ordered[0]
        for dup in ordered[1:]:
            matches.append(
                DuplicateMatch(
                    mac_image=dup,
                    external_image=keeper,
                    match_kind="exact",
                    sha256=digest,
                )
            )
    return matches


def find_internal_visual_duplicates(
    items: list[ImageEntry],
    *,
    keep_strategy: KeepStrategy = "oldest",
    threshold: int = 6,
    cache: HashCache,
    workers: int,
    errors: list[str],
    progress: ProgressCallback = _default_progress,
) -> list[DuplicateMatch]:
    """Find visually similar duplicates within a set of items using greedy keeper clustering."""
    matches: list[DuplicateMatch] = []

    images = [x for x in items if x.media_kind == "image"]
    if len(images) >= 2:
        progress(f"Computing visual hashes for {len(images):,} image(s)...")
        dhashes = _compute_dhash_batch(images, cache, workers, errors, progress, "within drive")
        ordered_imgs = sorted(dhashes.keys(), key=lambda e: _keeper_sort_key(e, keep_strategy))
        img_tree: BKTree[ImageEntry] = BKTree()
        for img in ordered_imgs:
            h = dhashes[img]
            hits = img_tree.search(h, threshold)
            if hits:
                best_dist, keeper = hits[0]
                matches.append(
                    DuplicateMatch(
                        mac_image=img,
                        external_image=keeper,
                        match_kind="visual",
                        dhash=format_dhash(h),
                        hamming_distance=best_dist,
                    )
                )
            else:
                img_tree.add(h, img)

    videos = [x for x in items if x.media_kind == "video"]
    if len(videos) >= 2:
        progress(f"Computing visual fingerprints for {len(videos):,} video(s)...")
        fps = _compute_video_fp_batch(videos, cache, workers, errors, progress, "within drive")
        ordered_vids = sorted(fps.keys(), key=lambda e: _keeper_sort_key(e, keep_strategy))
        vid_tree: BKTree[tuple[ImageEntry, VideoFingerprint]] = BKTree()
        candidate_radius = min(64, max(threshold * 2, threshold + 8))
        for vid in ordered_vids:
            fp = fps[vid]
            candidates = vid_tree.search(fp.center_hash, candidate_radius)
            best_dist: int | None = None
            best_keeper: ImageEntry | None = None
            for _cdist, (keeper, keeper_fp) in candidates:
                dist = video_fingerprint_distance(fp, keeper_fp)
                if dist is not None and dist <= threshold:
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_keeper = keeper
            if best_keeper is not None and best_dist is not None:
                matches.append(
                    DuplicateMatch(
                        mac_image=vid,
                        external_image=best_keeper,
                        match_kind="visual",
                        dhash=fp.serialize(),
                        hamming_distance=best_dist,
                    )
                )
            else:
                vid_tree.add(fp.center_hash, (vid, fp))

    return matches


DEFAULT_WITHIN_PHOTOS_ALBUM = "Duplicates in Apple Photos"


def run_within_deduplication(
    *,
    target_dirs: list[Path],
    duplicates_dir: Path,
    photos_library: Path | None = None,
    photos_album: str = DEFAULT_WITHIN_PHOTOS_ALBUM,
    add_photos_album: bool = True,
    media_filter: MediaFilter = "all",
    keep_strategy: KeepStrategy = "oldest",
    dry_run: bool = True,
    visual_mode: bool = False,
    visual_threshold: int = 6,
    workers: int = 4,
    cache_path: Path | None = None,
    extensions: frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
    video_extensions: frozenset[str] = DEFAULT_VIDEO_EXTENSIONS,
    progress: ProgressCallback = _default_progress,
) -> ScanSummary:
    """Find duplicates within `target_dirs` and/or Apple Photos library, keeping 1 copy per group."""
    if not target_dirs and photos_library is None:
        raise ValueError(
            "Provide at least one directory (--within) or enable --within-photos."
        )

    resolved_targets = [p.expanduser().resolve() for p in target_dirs]
    resolved_dups = duplicates_dir.expanduser().resolve()
    resolved_photos = photos_library.expanduser().resolve() if photos_library else None

    summary = ScanSummary(
        dry_run=dry_run,
        external_roots=[str(p) for p in resolved_targets],
        mac_roots=[],
        photos_library=str(resolved_photos) if resolved_photos else None,
        duplicates_dir=str(resolved_dups),
        visual_mode=visual_mode,
        visual_threshold=visual_threshold,
        media_filter=media_filter,
        mode="within",
        keep_strategy=keep_strategy,
        photos_album_name=photos_album if (resolved_photos and add_photos_album) else None,
    )

    # 1. Scan target directories (excluding the duplicates folder itself!).
    all_items: list[ImageEntry] = []
    seen_paths: set[Path] = set()
    for target_root in resolved_targets:
        progress(f"Scanning directory: {target_root}")
        found = scan_directory(
            target_root,
            "external",
            exclude_paths=[resolved_dups],
            media_filter=media_filter,
            extensions=extensions,
            video_extensions=video_extensions,
            errors=summary.errors,
            progress=progress,
        )
        for item in found:
            if item.path not in seen_paths:
                seen_paths.add(item.path)
                all_items.append(item)

    summary.external_images_scanned = sum(
        1 for x in all_items if x.source_kind != "photos_library" and x.media_kind == "image"
    )
    summary.external_videos_scanned = sum(
        1 for x in all_items if x.source_kind != "photos_library" and x.media_kind == "video"
    )
    if resolved_targets:
        progress(
            f"Found {summary.external_images_scanned:,} image(s) and "
            f"{summary.external_videos_scanned:,} video(s) in folder(s)."
        )

    # 1b. Optionally scan Apple Photos library (read-only).
    if resolved_photos is not None:
        progress(f"Scanning Apple Photos library (read-only): {resolved_photos}")
        photos_result = scan_photos_library(
            resolved_photos,
            media_filter=media_filter,
            extensions=extensions,
            video_extensions=video_extensions,
        )
        for item in photos_result.images:
            if item.path not in seen_paths:
                seen_paths.add(item.path)
                all_items.append(item)
        summary.photos_library_images_scanned = sum(
            1 for x in photos_result.images if x.media_kind == "image"
        )
        summary.photos_library_videos_scanned = sum(
            1 for x in photos_result.images if x.media_kind == "video"
        )
        summary.photos_library_cloud_only_skipped = photos_result.cloud_only_skipped
        summary.errors.extend(photos_result.warnings)
        progress(
            f"Found {summary.photos_library_images_scanned:,} local image(s) and "
            f"{summary.photos_library_videos_scanned:,} local video(s) in Apple Photos"
            + (
                f" ({photos_result.cloud_only_skipped:,} cloud-only skipped)"
                if photos_result.cloud_only_skipped
                else ""
            )
        )

    if len(all_items) < 2:
        return summary

    # 2. Detect internal exact (and optionally visual) duplicates.
    with HashCache(cache_path) as cache:
        exact_matches = find_internal_exact_duplicates(
            all_items,
            keep_strategy=keep_strategy,
            cache=cache,
            workers=workers,
            errors=summary.errors,
            progress=progress,
        )
        summary.exact_matches_found = len(exact_matches)

        matched_dup_paths = {m.mac_image.path for m in exact_matches}
        visual_matches: list[DuplicateMatch] = []
        if visual_mode:
            remaining = [item for item in all_items if item.path not in matched_dup_paths]
            if len(remaining) >= 2:
                progress(
                    f"Running internal visual similarity search (threshold <= {visual_threshold}) "
                    f"on {len(remaining):,} remaining file(s)..."
                )
                visual_matches = find_internal_visual_duplicates(
                    remaining,
                    keep_strategy=keep_strategy,
                    threshold=visual_threshold,
                    cache=cache,
                    workers=workers,
                    errors=summary.errors,
                    progress=progress,
                )
            summary.visual_matches_found = len(visual_matches)

    all_matches = sorted(
        [*exact_matches, *visual_matches],
        key=lambda m: (m.mac_image.source_kind, m.mac_image.media_kind, str(m.mac_image.path)),
    )
    if not all_matches:
        return summary

    # 3. Plan and optionally execute moves (regular folders) / safe copy+album (Apple Photos).
    if not dry_run:
        resolved_dups.mkdir(parents=True, exist_ok=True)

    reserved_dests: set[Path] = set()
    multiple_roots = len(resolved_targets) > 1
    photos_records_for_album: list[ActionRecord] = []

    for match in all_matches:
        dup_item = match.mac_image
        keeper_item = match.external_image
        dest = _plan_destination_path(dup_item, resolved_dups, multiple_roots, reserved_dests)
        summary.bytes_reclaimable += dup_item.size

        if dup_item.source_kind == "photos_library":
            planned_action = (
                "copy_and_album" if (add_photos_album and dup_item.photos_uuid) else "copy_only"
            )
            record = ActionRecord(
                source_path=str(dup_item.path),
                destination_path=str(dest),
                external_match_path=str(keeper_item.path),
                source_kind=dup_item.source_kind,
                match_kind=match.match_kind,
                action=planned_action,
                file_size=dup_item.size,
                media_kind=dup_item.media_kind,
                sha256=match.sha256,
                dhash=match.dhash,
                hamming_distance=match.hamming_distance,
                photos_uuid=dup_item.photos_uuid,
                original_filename=dup_item.original_filename,
            )
            if not dry_run:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(dup_item.path), str(dest))
                    summary.photos_copied_to_duplicates += 1
                    if planned_action == "copy_and_album":
                        photos_records_for_album.append(record)
                except OSError as exc:
                    record.error = str(exc)
                    record.action = "skipped"
                    summary.errors.append(
                        f"Failed copying Photos original {dup_item.path} -> {dest}: {exc}"
                    )
            summary.records.append(record)
        else:
            record = ActionRecord(
                source_path=str(dup_item.path),
                destination_path=str(dest),
                external_match_path=str(keeper_item.path),
                source_kind=dup_item.source_kind,
                match_kind=match.match_kind,
                action="move",
                file_size=dup_item.size,
                media_kind=dup_item.media_kind,
                sha256=match.sha256,
                dhash=match.dhash,
                hamming_distance=match.hamming_distance,
            )
            if not dry_run:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dup_item.path), str(dest))
                    summary.files_moved += 1
                except OSError as exc:
                    record.error = str(exc)
                    record.action = "skipped"
                    summary.errors.append(f"Failed moving {dup_item.path} -> {dest}: {exc}")
            summary.records.append(record)

    # 4. Add ONLY the extra duplicate Apple Photos items (never the keeper!) to Photos.app album.
    if not dry_run and photos_records_for_album:
        uuids = [r.photos_uuid for r in photos_records_for_album if r.photos_uuid]
        progress(
            f"Adding {len(uuids)} Apple Photos duplicate(s) to album '{photos_album}'..."
        )
        album_result = add_photos_to_album(uuids, album_name=photos_album)
        summary.photos_added_to_album = album_result.added
        if album_result.error:
            summary.photos_album_error = album_result.error
            summary.errors.append(album_result.error)
        else:
            for rec in photos_records_for_album:
                rec.added_to_photos_album = True

    return summary


def write_manifest_json(summary: ScanSummary, path: Path) -> Path:
    """Write a complete JSON manifest (also usable with `--undo`)."""
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "summary": asdict(summary),
    }
    resolved.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return resolved


def write_report_csv(summary: ScanSummary, path: Path) -> Path:
    """Write a human-friendly CSV report of all duplicate matches."""
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "media_kind",
        "source_kind",
        "match_kind",
        "action",
        "source_path",
        "destination_path",
        "external_match_path",
        "file_size",
        "hamming_distance",
        "sha256",
        "dhash",
        "photos_uuid",
        "original_filename",
        "added_to_photos_album",
        "error",
    ]
    with resolved.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in summary.records:
            writer.writerow(asdict(rec))
    return resolved


def undo_from_manifest(
    manifest_path: Path,
    *,
    dry_run: bool = False,
    remove_photos_copies: bool = False,
) -> dict[str, int | list[str]]:
    """Restore moved Mac folder files back to their original paths from a JSON manifest."""
    resolved = manifest_path.expanduser().resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))
    summary_data = data.get("summary", data)
    records = summary_data.get("records", [])

    restored = 0
    photos_copies_removed = 0
    skipped = 0
    errors: list[str] = []

    for rec in records:
        if rec.get("error"):
            skipped += 1
            continue
        action = rec.get("action")
        src = Path(rec["source_path"])
        dst = Path(rec["destination_path"])

        if action == "move":
            if not dst.exists():
                errors.append(f"Cannot restore (missing in duplicates folder): {dst}")
                continue
            if src.exists():
                errors.append(f"Cannot restore (destination already exists): {src}")
                continue
            if not dry_run:
                try:
                    src.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst), str(src))
                    # Clean up empty parent directories left behind inside duplicates folder.
                    parent = dst.parent
                    try:
                        while parent.exists() and not any(parent.iterdir()):
                            parent.rmdir()
                            parent = parent.parent
                    except OSError:
                        pass
                except OSError as exc:
                    errors.append(f"Failed restoring {dst} -> {src}: {exc}")
                    continue
            restored += 1
        elif action in ("copy_and_album", "copy_only") and remove_photos_copies:
            if dst.exists():
                if not dry_run:
                    try:
                        os.unlink(dst)
                    except OSError as exc:
                        errors.append(f"Failed removing Photos copy {dst}: {exc}")
                        continue
                photos_copies_removed += 1
        else:
            skipped += 1

    return {
        "restored": restored,
        "photos_copies_removed": photos_copies_removed,
        "skipped": skipped,
        "errors": errors,
    }
