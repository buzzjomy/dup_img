"""Data models for duplicate media (image & video) discovery and deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SourceKind = Literal["external", "mac_folder", "photos_library"]
MediaKind = Literal["image", "video"]
MediaFilter = Literal["all", "images", "videos"]
KeepStrategy = Literal["oldest", "shortest-path", "newest"]
ScanMode = Literal["cross_drive", "within"]
MatchKind = Literal["exact", "visual"]
ActionKind = Literal["move", "copy_and_album", "copy_only", "skipped"]


@dataclass(frozen=True)
class ImageEntry:
    """Represents a discovered media file (image or video) on disk or in Apple Photos."""

    path: Path
    size: int
    mtime_ns: int
    source_kind: SourceKind
    root_dir: Path
    media_kind: MediaKind = "image"
    # Optional Apple Photos metadata (populated when source_kind == "photos_library")
    photos_uuid: str | None = None
    original_filename: str | None = None

    @property
    def display_name(self) -> str:
        return self.original_filename or self.path.name


# Alias for clarity in video/mixed-media contexts while keeping ImageEntry backwards-compatible.
MediaEntry = ImageEntry


@dataclass(frozen=True)
class DuplicateMatch:
    """A Mac media file that matches a file already present on the external drive."""

    mac_image: ImageEntry
    external_image: ImageEntry
    match_kind: MatchKind
    sha256: str | None = None
    dhash: str | None = None
    hamming_distance: int | None = None


@dataclass
class ActionRecord:
    """Record of an action taken (or planned in dry-run mode) for one duplicate."""

    source_path: str
    destination_path: str
    external_match_path: str
    source_kind: SourceKind
    match_kind: MatchKind
    action: ActionKind
    file_size: int
    media_kind: MediaKind = "image"
    sha256: str | None = None
    dhash: str | None = None
    hamming_distance: int | None = None
    photos_uuid: str | None = None
    original_filename: str | None = None
    added_to_photos_album: bool = False
    error: str | None = None


@dataclass
class ScanSummary:
    """Aggregate statistics and records from a scan/deduplication run."""

    dry_run: bool
    external_roots: list[str]
    mac_roots: list[str]
    photos_library: str | None
    duplicates_dir: str
    visual_mode: bool
    visual_threshold: int
    media_filter: MediaFilter = "all"
    mode: ScanMode = "cross_drive"
    keep_strategy: KeepStrategy | None = None
    external_images_scanned: int = 0
    external_videos_scanned: int = 0
    mac_folder_images_scanned: int = 0
    mac_folder_videos_scanned: int = 0
    photos_library_images_scanned: int = 0
    photos_library_videos_scanned: int = 0
    photos_library_cloud_only_skipped: int = 0
    exact_matches_found: int = 0
    visual_matches_found: int = 0
    files_moved: int = 0
    photos_copied_to_duplicates: int = 0
    photos_added_to_album: int = 0
    photos_album_name: str | None = None
    photos_album_error: str | None = None
    bytes_reclaimable: int = 0
    errors: list[str] = field(default_factory=list)
    records: list[ActionRecord] = field(default_factory=list)
