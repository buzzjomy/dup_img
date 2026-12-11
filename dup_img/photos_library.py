"""Safe, read-only Apple Photos library scanner and Photos.app album integration.

Supports both photos (ZKIND=0) and videos (ZKIND=1).

IMPORTANT: Moving or deleting files directly inside a `.photoslibrary` bundle
corrupts Apple Photos' internal SQLite database. This module ONLY reads from
the library (using a temporary snapshot of `Photos.sqlite`) and uses Photos.app's
official AppleScript interface to collect duplicates into a dedicated album so
the user can review and delete them safely inside Photos.app.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .models import ImageEntry, MediaFilter, MediaKind
from .scanner import (
    DEFAULT_IMAGE_EXTENSIONS,
    DEFAULT_VIDEO_EXTENSIONS,
    classify_media_filename,
)

DEFAULT_PHOTOS_LIBRARY = Path("~/Pictures/Photos Library.photoslibrary")
DEFAULT_PHOTOS_ALBUM = "Duplicates on External Drive"

_UUID_RE = re.compile(
    r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"
)

# AppleScript passed via stdin; receives argv = [album_name, uuid1, uuid2, ...].
_ADD_TO_ALBUM_APPLESCRIPT = r"""
on run argv
    set albumName to item 1 of argv
    set uuidList to items 2 thru (count of argv) of argv
    set addedCount to 0

    tell application "Photos"
        if not (exists album albumName) then
            make new album named albumName
        end if
        set targetAlbum to album albumName

        set foundItems to {}
        repeat with u in uuidList
            set uText to u as text
            try
                set m to media item id (uText & "/L0/001")
                set end of foundItems to m
            on error
                try
                    set m to media item id uText
                    set end of foundItems to m
                end try
            end try
        end repeat

        if (count of foundItems) > 0 then
            add foundItems to targetAlbum
            set addedCount to (count of foundItems)
        end if
    end tell

    return addedCount as text
end run
"""


@dataclass
class PhotosScanResult:
    """Output of scanning an Apple Photos library."""

    images: list[ImageEntry] = field(default_factory=list)
    cloud_only_skipped: int = 0
    used_database: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class AlbumUpdateResult:
    """Result of adding duplicate Photos assets into an Apple Photos album."""

    album_name: str
    requested: int
    added: int
    error: str | None = None


def _copy_sqlite_snapshot(db_path: Path, temp_dir: Path) -> Path:
    """Copy Photos.sqlite (plus WAL/SHM if present) so we never lock the live DB."""
    dest = temp_dir / db_path.name
    shutil.copy2(db_path, dest)
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            try:
                shutil.copy2(sidecar, temp_dir / sidecar.name)
            except OSError:
                pass
    return dest


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row[1] for row in rows}


def _scan_via_photos_sqlite(
    library_root: Path,
    originals_dir: Path,
    media_filter: MediaFilter,
    image_extensions: frozenset[str],
    video_extensions: frozenset[str],
) -> PhotosScanResult:
    """Query a read-only snapshot of database/Photos.sqlite for active original media."""
    result = PhotosScanResult(used_database=True)
    db_path = library_root / "database" / "Photos.sqlite"
    if not db_path.exists():
        raise FileNotFoundError(f"Photos.sqlite not found in {library_root}")

    with tempfile.TemporaryDirectory(prefix="dup_img_photos_db_") as tmp:
        snap_path = _copy_sqlite_snapshot(db_path, Path(tmp))
        conn = sqlite3.connect(f"file:{snap_path}?mode=ro", uri=True)
        try:
            asset_cols = _table_columns(conn, "ZASSET")
            if not {"ZUUID", "ZDIRECTORY", "ZFILENAME"}.issubset(asset_cols):
                raise RuntimeError("Unexpected Photos.sqlite ZASSET schema")

            has_attrs = False
            attr_cols = _table_columns(conn, "ZADDITIONALASSETATTRIBUTES")
            if {"ZASSET", "ZORIGINALFILENAME"}.issubset(attr_cols) and "Z_PK" in asset_cols:
                has_attrs = True

            has_kind = "ZKIND" in asset_cols
            select_orig = (
                "COALESCE(attr.ZORIGINALFILENAME, a.ZFILENAME)"
                if has_attrs
                else "a.ZFILENAME"
            )
            select_kind = "COALESCE(a.ZKIND, 0)" if has_kind else "NULL"
            join_clause = (
                "LEFT JOIN ZADDITIONALASSETATTRIBUTES attr ON attr.ZASSET = a.Z_PK"
                if has_attrs
                else ""
            )

            where_parts = ["a.ZFILENAME IS NOT NULL", "a.ZDIRECTORY IS NOT NULL"]
            if "ZTRASHEDSTATE" in asset_cols:
                where_parts.append("COALESCE(a.ZTRASHEDSTATE, 0) = 0")
            if has_kind:
                if media_filter == "images":
                    where_parts.append("COALESCE(a.ZKIND, 0) = 0")
                elif media_filter == "videos":
                    where_parts.append("COALESCE(a.ZKIND, 0) = 1")
                else:
                    where_parts.append("COALESCE(a.ZKIND, 0) IN (0, 1)")

            query = f"""
                SELECT a.ZUUID, a.ZDIRECTORY, a.ZFILENAME, {select_orig}, {select_kind}
                FROM ZASSET a
                {join_clause}
                WHERE {' AND '.join(where_parts)}
            """

            for uuid_val, directory, filename, orig_name, zkind in conn.execute(query):
                if not filename:
                    continue
                detected_kind = classify_media_filename(
                    str(filename),
                    media_filter=media_filter,
                    image_extensions=image_extensions,
                    video_extensions=video_extensions,
                )
                if detected_kind is None:
                    continue
                media_kind: MediaKind = "video" if zkind == 1 else detected_kind

                candidate = originals_dir / str(directory) / str(filename)
                if not candidate.exists():
                    # Common when "Optimize Mac Storage" is enabled in iCloud Photos.
                    result.cloud_only_skipped += 1
                    continue
                try:
                    st = candidate.stat()
                except OSError as exc:
                    result.warnings.append(f"Cannot stat {candidate}: {exc}")
                    continue
                if st.st_size == 0:
                    continue
                result.images.append(
                    ImageEntry(
                        path=candidate.resolve(),
                        size=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                        source_kind="photos_library",
                        root_dir=library_root,
                        media_kind=media_kind,
                        photos_uuid=str(uuid_val) if uuid_val else None,
                        original_filename=str(orig_name) if orig_name else str(filename),
                    )
                )
        finally:
            conn.close()

    return result


def _scan_originals_filesystem(
    library_root: Path,
    originals_dir: Path,
    media_filter: MediaFilter,
    image_extensions: frozenset[str],
    video_extensions: frozenset[str],
) -> PhotosScanResult:
    """Fallback scanner that walks `originals/` or `Masters/` directly."""
    result = PhotosScanResult(used_database=False)
    for dirpath, _dirnames, filenames in os.walk(originals_dir, followlinks=False):
        current = Path(dirpath)
        for filename in filenames:
            media_kind = classify_media_filename(
                filename,
                media_filter=media_filter,
                image_extensions=image_extensions,
                video_extensions=video_extensions,
            )
            if media_kind is None:
                continue
            file_path = current / filename
            if file_path.is_symlink():
                continue
            try:
                st = file_path.stat()
            except OSError as exc:
                result.warnings.append(f"Cannot stat {file_path}: {exc}")
                continue
            if st.st_size == 0:
                continue
            stem = file_path.stem
            uuid_val = stem if _UUID_RE.match(stem) else None
            result.images.append(
                ImageEntry(
                    path=file_path.resolve(),
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    source_kind="photos_library",
                    root_dir=library_root,
                    media_kind=media_kind,
                    photos_uuid=uuid_val,
                    original_filename=filename,
                )
            )
    return result


def scan_photos_library(
    library_path: Path = DEFAULT_PHOTOS_LIBRARY,
    *,
    media_filter: MediaFilter = "all",
    extensions: frozenset[str] = DEFAULT_IMAGE_EXTENSIONS,
    video_extensions: frozenset[str] = DEFAULT_VIDEO_EXTENSIONS,
) -> PhotosScanResult:
    """Safely scan an Apple Photos `.photoslibrary` bundle without modifying it."""
    library_root = library_path.expanduser().resolve()
    if not library_root.exists():
        raise FileNotFoundError(f"Apple Photos library not found: {library_path}")

    originals_dir = library_root / "originals"
    if not originals_dir.is_dir():
        # Legacy macOS Mojave and earlier used "Masters".
        originals_dir = library_root / "Masters"
    if not originals_dir.is_dir():
        raise FileNotFoundError(
            f"Could not locate 'originals' or 'Masters' folder inside {library_root}. "
            "Make sure Terminal has Full Disk Access in macOS System Settings -> "
            "Privacy & Security -> Full Disk Access."
        )

    db_path = library_root / "database" / "Photos.sqlite"
    if db_path.exists():
        try:
            return _scan_via_photos_sqlite(
                library_root,
                originals_dir,
                media_filter,
                extensions,
                video_extensions,
            )
        except Exception as exc:
            fallback = _scan_originals_filesystem(
                library_root,
                originals_dir,
                media_filter,
                extensions,
                video_extensions,
            )
            fallback.warnings.append(
                f"Could not read Photos.sqlite ({exc}); fell back to scanning {originals_dir.name}/."
            )
            return fallback

    return _scan_originals_filesystem(
        library_root,
        originals_dir,
        media_filter,
        extensions,
        video_extensions,
    )


def add_photos_to_album(
    uuids: list[str],
    album_name: str = DEFAULT_PHOTOS_ALBUM,
    *,
    batch_size: int = 50,
) -> AlbumUpdateResult:
    """Add matched Photos assets (photos or videos, by UUID) into a Photos.app album."""
    unique_uuids = list(dict.fromkeys(u for u in uuids if u))
    if not unique_uuids:
        return AlbumUpdateResult(album_name=album_name, requested=0, added=0)

    if shutil.which("osascript") is None:
        return AlbumUpdateResult(
            album_name=album_name,
            requested=len(unique_uuids),
            added=0,
            error="`osascript` not found; cannot create Apple Photos album.",
        )

    total_added = 0
    for i in range(0, len(unique_uuids), batch_size):
        batch = unique_uuids[i : i + batch_size]
        try:
            proc = subprocess.run(
                ["osascript", "-", album_name, *batch],
                input=_ADD_TO_ALBUM_APPLESCRIPT,
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return AlbumUpdateResult(
                album_name=album_name,
                requested=len(unique_uuids),
                added=total_added,
                error=(
                    "Photos.app AppleScript timed out after 120s. "
                    "Check if macOS is showing an Automation permission pop-up behind your terminal."
                ),
            )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return AlbumUpdateResult(
                album_name=album_name,
                requested=len(unique_uuids),
                added=total_added,
                error=(
                    f"Photos.app AppleScript failed: {err}. "
                    "Grant Automation permission for Terminal -> Photos in "
                    "System Settings -> Privacy & Security -> Automation."
                ),
            )
        try:
            total_added += int(proc.stdout.strip() or "0")
        except ValueError:
            pass

    return AlbumUpdateResult(
        album_name=album_name,
        requested=len(unique_uuids),
        added=total_added,
    )
