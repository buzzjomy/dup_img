"""Filesystem scanner for external hard drives and regular macOS folders."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Iterable

from .models import ImageEntry, MediaFilter, MediaKind, SourceKind

# Common image formats across macOS, iOS, cameras, and web downloads.
DEFAULT_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".heic",
        ".heif",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
        ".jp2",
        ".j2k",
        ".avif",
        ".dng",
        ".cr2",
        ".cr3",
        ".nef",
        ".arw",
        ".orf",
        ".rw2",
        ".raf",
        ".pef",
        ".srw",
    }
)

# Common video formats across iPhone/macOS, cameras, and web downloads.
DEFAULT_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".m4v",
        ".avi",
        ".mkv",
        ".wmv",
        ".flv",
        ".webm",
        ".mts",
        ".m2ts",
        ".3gp",
        ".3g2",
        ".mpg",
        ".mpeg",
        ".vob",
        ".ogv",
        ".ts",
    }
)

# System / trash / indexing / backup directories that should never be scanned.
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".Spotlight-V100",
        ".Trashes",
        ".fseventsd",
        ".TemporaryItems",
        ".DocumentRevisions-V100",
        "$RECYCLE.BIN",
        "System Volume Information",
        "__MACOSX",
        ".git",
        "Backups.backupdb",
    }
)

# macOS bundle extensions that should not be walked during regular folder scans.
SKIP_BUNDLE_SUFFIXES: tuple[str, ...] = (
    ".photoslibrary",
    ".photolibrary",
    ".aplibrary",
    ".app",
    ".framework",
    ".kext",
    ".bundle",
    ".sparsebundle",
    ".backup",
    ".inprogress",
    ".timemachine",
)


def is_image_filename(
    name: str,
    extensions: frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
) -> bool:
    """Return True if filename looks like a real image (excluding AppleDouble/hidden)."""
    if not name or name.startswith(".") or name.startswith("._"):
        return False
    _, ext = os.path.splitext(name)
    return ext.lower() in extensions


def is_video_filename(
    name: str,
    extensions: frozenset[str] = DEFAULT_VIDEO_EXTENSIONS,
) -> bool:
    """Return True if filename looks like a real video (excluding AppleDouble/hidden)."""
    if not name or name.startswith(".") or name.startswith("._"):
        return False
    _, ext = os.path.splitext(name)
    return ext.lower() in extensions


def classify_media_filename(
    name: str,
    *,
    media_filter: MediaFilter = "all",
    image_extensions: frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
    video_extensions: frozenset[str] = DEFAULT_VIDEO_EXTENSIONS,
) -> MediaKind | None:
    """Return 'image', 'video', or None based on extension and active media_filter."""
    if not name or name.startswith(".") or name.startswith("._"):
        return None
    _, ext = os.path.splitext(name)
    lower = ext.lower()
    if media_filter in ("all", "images") and lower in image_extensions:
        return "image"
    if media_filter in ("all", "videos") and lower in video_extensions:
        return "video"
    return None


def is_subpath(path: Path, parent: Path) -> bool:
    """Return True if `path` is equal to or inside `parent`."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def list_external_volumes(volumes_root: Path = Path("/Volumes")) -> list[Path]:
    """List mounted external volumes under /Volumes, excluding the boot volume."""
    if not volumes_root.exists() or not volumes_root.is_dir():
        return []

    root_dev = os.stat("/").st_dev
    results: list[Path] = []
    for entry in sorted(volumes_root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        try:
            # The boot volume under /Volumes is typically a symlink to "/".
            if entry.is_symlink() and entry.resolve() == Path("/"):
                continue
            if not entry.is_dir():
                continue
            st = os.stat(entry)
            if st.st_dev == root_dev:
                continue
            results.append(entry)
        except OSError:
            continue
    return results


def scan_directory(
    root: Path,
    source_kind: SourceKind,
    *,
    exclude_paths: Iterable[Path] = (),
    media_filter: MediaFilter = "all",
    extensions: frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
    video_extensions: frozenset[str] = DEFAULT_VIDEO_EXTENSIONS,
    errors: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[ImageEntry]:
    """Recursively scan `root` for images and/or videos, safely skipping bundles and exclusions."""
    resolved_root = root.expanduser().resolve()
    if not resolved_root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not resolved_root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root}")

    resolved_excludes = [p.expanduser().resolve() for p in exclude_paths]
    items: list[ImageEntry] = []
    dirs_visited = 0
    files_seen = 0
    last_report = time.monotonic()

    def _is_excluded(candidate: Path) -> bool:
        try:
            cand_res = candidate.resolve()
        except OSError:
            return True
        return any(
            cand_res == ex or ex in cand_res.parents for ex in resolved_excludes
        )

    def _on_walk_error(exc: OSError) -> None:
        if errors is not None:
            errors.append(f"Cannot read directory {exc.filename}: {exc.strerror}")

    for dirpath, dirnames, filenames in os.walk(
        resolved_root,
        topdown=True,
        followlinks=False,
        onerror=_on_walk_error,
    ):
        dirs_visited += 1
        current_dir = Path(dirpath)

        # Prune excluded directories, hidden dirs, system dirs, and macOS bundles in-place.
        pruned: list[str] = []
        for dirname in dirnames:
            if dirname in SKIP_DIR_NAMES or dirname.startswith("."):
                continue
            lower = dirname.lower()
            if lower.endswith(SKIP_BUNDLE_SUFFIXES):
                continue
            child = current_dir / dirname
            if child.is_symlink():
                continue
            if _is_excluded(child):
                continue
            pruned.append(dirname)
        dirnames[:] = pruned

        for filename in filenames:
            files_seen += 1
            media_kind = classify_media_filename(
                filename,
                media_filter=media_filter,
                image_extensions=extensions,
                video_extensions=video_extensions,
            )
            if media_kind is None:
                continue
            file_path = current_dir / filename
            if file_path.is_symlink():
                continue
            if _is_excluded(file_path):
                continue
            try:
                st = file_path.stat()
            except OSError as exc:
                if errors is not None:
                    errors.append(f"Cannot stat {file_path}: {exc}")
                continue
            if st.st_size == 0:
                continue
            items.append(
                ImageEntry(
                    path=file_path,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    source_kind=source_kind,
                    root_dir=resolved_root,
                    media_kind=media_kind,
                )
            )

        if progress is not None:
            now = time.monotonic()
            if now - last_report >= 2.0:
                last_report = now
                progress(
                    f"Scanning {resolved_root.name}: {dirs_visited:,} folders, "
                    f"{files_seen:,} files checked ({len(items):,} media found)..."
                )

    return items
