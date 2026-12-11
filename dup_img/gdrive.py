"""Find and move duplicate files directly inside Google Drive.

Uses Google Drive's server-side `md5Checksum` so exact deduplication requires
ZERO file downloads and moves are instant server-side parent updates.

Features:
- Dry-run by default (pass `--execute` to actually move files in Google Drive).
- Automatically creates (or reuses) a `Duplicates` folder in Google Drive.
- Never re-scans files already inside the `Duplicates` folder (or its subfolders).
- Supports scanning all of My Drive or scoping to a specific folder (`--folder-id` / `--folder-name`).
- Filters by media type (`any`, `media`, `images`, `videos`).
- Deterministic keep strategy (`oldest`, `shortest-path`, `newest`).
- Full JSON manifest, CSV report, and `--undo` restoration back to original folders.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

from .models import KeepStrategy
from .scanner import DEFAULT_IMAGE_EXTENSIONS, DEFAULT_VIDEO_EXTENSIONS

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_APPS_MIME_PREFIX = "application/vnd.google-apps."

DEFAULT_CREDENTIALS_PATH = Path("credentials.json")
DEFAULT_TOKEN_PATH = Path("~/.config/dup_img/gdrive_token.json")
DEFAULT_GDRIVE_DUPLICATES_FOLDER = "Duplicates"

DriveMediaFilter = Literal["any", "media", "images", "videos"]
DriveFileKind = Literal["image", "video", "other"]
ProgressCallback = Callable[[str], None]


def _default_progress(_msg: str) -> None:
    pass


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


@dataclass(frozen=True)
class DriveFile:
    """Represents a file discovered in Google Drive."""

    id: str
    name: str
    mime_type: str
    size: int
    md5_checksum: str
    parents: tuple[str, ...]
    created_time: str
    modified_time: str
    web_view_link: str = ""
    media_kind: DriveFileKind = "other"
    display_path: str = ""


@dataclass
class DriveActionRecord:
    """Record of a duplicate file move (planned or executed) in Google Drive."""

    file_id: str
    file_name: str
    file_path: str
    kept_file_id: str
    kept_file_path: str
    original_parents: list[str]
    destination_folder_id: str
    destination_folder_name: str
    media_kind: DriveFileKind
    mime_type: str
    file_size: int
    md5_checksum: str
    web_view_link: str = ""
    kept_web_view_link: str = ""
    action: Literal["move", "skipped"] = "move"
    error: str | None = None


@dataclass
class DriveScanSummary:
    """Summary of a Google Drive deduplication run."""

    dry_run: bool
    media_filter: DriveMediaFilter
    keep_strategy: KeepStrategy
    scope_folder_id: str | None
    scope_folder_name: str | None
    duplicates_folder_name: str
    duplicates_folder_id: str | None = None
    files_scanned: int = 0
    images_scanned: int = 0
    videos_scanned: int = 0
    other_files_scanned: int = 0
    duplicates_found: int = 0
    files_moved: int = 0
    bytes_reclaimable: int = 0
    errors: list[str] = field(default_factory=list)
    records: list[DriveActionRecord] = field(default_factory=list)


def classify_drive_file(name: str, mime_type: str) -> DriveFileKind:
    """Classify a Google Drive file as 'image', 'video', or 'other'."""
    if mime_type.startswith("image/"):
        return "image"
    if mime_type.startswith("video/"):
        return "video"
    ext = Path(name).suffix.lower()
    if ext in DEFAULT_IMAGE_EXTENSIONS:
        return "image"
    if ext in DEFAULT_VIDEO_EXTENSIONS:
        return "video"
    return "other"


def matches_drive_media_filter(kind: DriveFileKind, media_filter: DriveMediaFilter) -> bool:
    if media_filter == "any":
        return True
    if media_filter == "media":
        return kind in ("image", "video")
    if media_filter == "images":
        return kind == "image"
    if media_filter == "videos":
        return kind == "video"
    return True


def _execute_with_retry(request: Any, max_retries: int = 5) -> Any:
    """Execute a googleapiclient HttpRequest with exponential backoff on rate limits / 5xx."""
    delay = 1.0
    for attempt in range(max_retries):
        try:
            return request.execute()
        except Exception as exc:
            status = getattr(getattr(exc, "resp", None), "status", None)
            retryable = status in (403, 429, 500, 502, 503, 504)
            if status == 403:
                # Only retry 403 when it's a rate/quota limit, not a genuine permission error.
                msg = str(exc).lower()
                retryable = any(
                    token in msg
                    for token in ("ratelimitexceeded", "userratelimitexceeded", "quota", "backenderror")
                )
            if not retryable or attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 30.0)
    raise RuntimeError("Unreachable retry loop exit")


def build_drive_service(
    credentials_path: Path = DEFAULT_CREDENTIALS_PATH,
    token_path: Path = DEFAULT_TOKEN_PATH,
) -> Any:
    """Authenticate via OAuth 2.0 and return a Google Drive v3 API service object."""
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError(
            "Google Drive dependencies are not installed.\n"
            "Run: pip3 install -r requirements-gdrive.txt"
        ) from exc

    resolved_creds = credentials_path.expanduser().resolve()
    resolved_token = token_path.expanduser().resolve()

    creds = None
    if resolved_token.exists():
        creds = Credentials.from_authorized_user_file(str(resolved_token), DRIVE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not resolved_creds.exists():
                raise FileNotFoundError(
                    f"Google OAuth credentials file not found: {resolved_creds}\n"
                    "Download a Desktop App OAuth client JSON from Google Cloud Console "
                    "(APIs & Services -> Credentials) and save it as `credentials.json` "
                    "(or pass --credentials /path/to/credentials.json)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(resolved_creds), DRIVE_SCOPES)
            creds = flow.run_local_server(port=0)
        resolved_token.parent.mkdir(parents=True, exist_ok=True)
        resolved_token.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _list_all_pages(
    service: Any,
    *,
    q: str,
    fields: str,
    progress: ProgressCallback = _default_progress,
    label: str = "items",
) -> list[dict[str, Any]]:
    """Fetch all pages from Drive `files.list`."""
    results: list[dict[str, Any]] = []
    page_token: str | None = None
    last_report = time.monotonic()

    while True:
        req = service.files().list(
            q=q,
            spaces="drive",
            pageSize=1000,
            fields=f"nextPageToken, files({fields})",
            pageToken=page_token,
            supportsAllDrives=False,
        )
        resp = _execute_with_retry(req)
        batch = resp.get("files", [])
        results.extend(batch)
        page_token = resp.get("nextPageToken")

        now = time.monotonic()
        if not page_token or now - last_report >= 2.0:
            last_report = now
            progress(f"Fetched {len(results):,} {label} from Google Drive...")

        if not page_token:
            break

    return results


def _build_folder_maps(
    folders: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    by_id: dict[str, dict[str, Any]] = {}
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for folder in folders:
        fid = folder["id"]
        by_id[fid] = folder
        for parent_id in folder.get("parents", []):
            children_by_parent[parent_id].append(fid)
    return by_id, children_by_parent


def _collect_subtree_ids(root_id: str, children_by_parent: dict[str, list[str]]) -> set[str]:
    """Return root_id and all descendant folder IDs."""
    subtree: set[str] = set()
    stack = [root_id]
    while stack:
        current = stack.pop()
        if current in subtree:
            continue
        subtree.add(current)
        stack.extend(children_by_parent.get(current, []))
    return subtree


def _resolve_folder_path(
    parent_ids: tuple[str, ...],
    file_name: str,
    folders_by_id: dict[str, dict[str, Any]],
) -> str:
    """Reconstruct a readable Google Drive path such as `My Drive/2024/IMG_001.JPG`."""
    if not parent_ids:
        return file_name
    parts: list[str] = [file_name]
    visited: set[str] = set()
    curr: str | None = parent_ids[0]
    while curr and curr not in visited:
        visited.add(curr)
        folder = folders_by_id.get(curr)
        if not folder:
            parts.append("My Drive")
            break
        parts.append(folder.get("name", curr))
        parents = folder.get("parents", [])
        curr = parents[0] if parents else None
    return "/".join(reversed(parts))


def _find_or_create_duplicates_folder(
    service: Any,
    *,
    folder_name: str,
    folder_id: str | None,
    parent_id: str | None,
    folders_by_id: dict[str, dict[str, Any]],
    dry_run: bool,
) -> tuple[str | None, str]:
    """Locate an existing Duplicates folder, or create it when executing."""
    if folder_id:
        existing = folders_by_id.get(folder_id)
        if existing:
            return folder_id, existing.get("name", folder_name)
        meta = _execute_with_retry(
            service.files().get(fileId=folder_id, fields="id, name, mimeType, trashed")
        )
        if meta.get("trashed"):
            raise ValueError(f"Specified --duplicates-folder-id ({folder_id}) is in Trash.")
        if meta.get("mimeType") != FOLDER_MIME:
            raise ValueError(f"Specified --duplicates-folder-id ({folder_id}) is not a folder.")
        return meta["id"], meta.get("name", folder_name)

    # Search for an existing folder with matching name at the desired parent (or My Drive root).
    escaped = folder_name.replace("'", "\\'")
    parent_clause = f"'{parent_id}' in parents" if parent_id else "'root' in parents"
    q = (
        f"name = '{escaped}' and mimeType = '{FOLDER_MIME}' "
        f"and {parent_clause} and trashed = false"
    )
    resp = _execute_with_retry(
        service.files().list(q=q, spaces="drive", pageSize=10, fields="files(id, name)")
    )
    existing_matches = resp.get("files", [])
    if existing_matches:
        return existing_matches[0]["id"], existing_matches[0]["name"]

    if dry_run:
        return None, folder_name

    body: dict[str, Any] = {"name": folder_name, "mimeType": FOLDER_MIME}
    if parent_id:
        body["parents"] = [parent_id]
    created = _execute_with_retry(service.files().create(body=body, fields="id, name"))
    return created["id"], created["name"]


def _resolve_scope_folder(
    service: Any,
    *,
    folder_id: str | None,
    folder_name: str | None,
    folders_by_id: dict[str, dict[str, Any]],
) -> tuple[str | None, str | None]:
    if folder_id:
        existing = folders_by_id.get(folder_id)
        if existing:
            return folder_id, existing.get("name", folder_id)
        meta = _execute_with_retry(
            service.files().get(fileId=folder_id, fields="id, name, mimeType, trashed")
        )
        if meta.get("trashed") or meta.get("mimeType") != FOLDER_MIME:
            raise ValueError(f"Invalid --folder-id: {folder_id}")
        return meta["id"], meta.get("name", folder_id)

    if folder_name:
        matches = [f for f in folders_by_id.values() if f.get("name") == folder_name]
        if not matches:
            raise FileNotFoundError(f"No folder named '{folder_name}' found in Google Drive.")
        if len(matches) > 1:
            choices = "\n".join(
                f"  --folder-id {m['id']}  ({_resolve_folder_path(tuple(m.get('parents', [])), m['name'], folders_by_id)})"
                for m in matches[:10]
            )
            raise ValueError(
                f"Multiple folders named '{folder_name}' exist. Please specify one with --folder-id:\n{choices}"
            )
        return matches[0]["id"], matches[0]["name"]

    return None, None


def _keeper_sort_key(item: DriveFile, keep_strategy: KeepStrategy) -> tuple[object, ...]:
    depth = item.display_path.count("/")
    length = len(item.display_path)
    ts = item.modified_time or item.created_time or ""
    if keep_strategy == "shortest-path":
        return (depth, length, ts, item.display_path, item.id)
    if keep_strategy == "newest":
        # Invert ISO-8601 timestamp string lexicographically via negative ordinal tuple?
        # Simpler: parse ISO timestamp to epoch seconds.
        try:
            epoch = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() if ts else 0.0
        except ValueError:
            epoch = 0.0
        return (-epoch, depth, length, item.display_path, item.id)
    # Default: "oldest"
    return (ts, depth, length, item.display_path, item.id)


def run_gdrive_deduplication(
    service: Any,
    *,
    duplicates_folder_name: str = DEFAULT_GDRIVE_DUPLICATES_FOLDER,
    duplicates_folder_id: str | None = None,
    scope_folder_id: str | None = None,
    scope_folder_name: str | None = None,
    media_filter: DriveMediaFilter = "any",
    keep_strategy: KeepStrategy = "oldest",
    include_shared: bool = False,
    dry_run: bool = True,
    progress: ProgressCallback = _default_progress,
) -> DriveScanSummary:
    """Scan Google Drive for exact (MD5) duplicates and move extras into a Drive folder."""
    owner_clause = "" if include_shared else " and 'me' in owners"

    # 1. Fetch all non-trashed folders to reconstruct paths and handle subtrees cleanly.
    progress("Loading folder structure from Google Drive...")
    folders = _list_all_pages(
        service,
        q=f"mimeType = '{FOLDER_MIME}' and trashed = false{owner_clause}",
        fields="id, name, parents",
        progress=progress,
        label="folder(s)",
    )
    folders_by_id, children_by_parent = _build_folder_maps(folders)

    # 2. Resolve optional scope folder & Duplicates destination folder.
    resolved_scope_id, resolved_scope_name = _resolve_scope_folder(
        service,
        folder_id=scope_folder_id,
        folder_name=scope_folder_name,
        folders_by_id=folders_by_id,
    )
    scope_folder_ids = (
        _collect_subtree_ids(resolved_scope_id, children_by_parent)
        if resolved_scope_id
        else None
    )

    dup_folder_id, dup_folder_name = _find_or_create_duplicates_folder(
        service,
        folder_name=duplicates_folder_name,
        folder_id=duplicates_folder_id,
        parent_id=resolved_scope_id,
        folders_by_id=folders_by_id,
        dry_run=dry_run,
    )
    excluded_folder_ids = (
        _collect_subtree_ids(dup_folder_id, children_by_parent)
        if dup_folder_id
        else set()
    )

    summary = DriveScanSummary(
        dry_run=dry_run,
        media_filter=media_filter,
        keep_strategy=keep_strategy,
        scope_folder_id=resolved_scope_id,
        scope_folder_name=resolved_scope_name,
        duplicates_folder_name=dup_folder_name,
        duplicates_folder_id=dup_folder_id,
    )

    # 3. Fetch all non-trashed binary files (Drive computes md5Checksum server-side!).
    progress("Listing files from Google Drive (no downloads needed)...")
    raw_files = _list_all_pages(
        service,
        q=f"mimeType != '{FOLDER_MIME}' and trashed = false{owner_clause}",
        fields="id, name, mimeType, size, md5Checksum, parents, createdTime, modifiedTime, webViewLink",
        progress=progress,
        label="file(s)",
    )

    # 4. Filter files (skip Google Docs without MD5, skip Duplicates subtree, apply scope & media filter).
    candidates: list[DriveFile] = []
    for raw in raw_files:
        mime = raw.get("mimeType", "")
        md5 = raw.get("md5Checksum")
        if not md5 or mime.startswith(GOOGLE_APPS_MIME_PREFIX):
            continue

        parents = tuple(raw.get("parents", []))
        if excluded_folder_ids and any(p in excluded_folder_ids for p in parents):
            continue
        if scope_folder_ids is not None and not any(p in scope_folder_ids for p in parents):
            continue

        size = int(raw.get("size") or 0)
        if size == 0:
            continue

        name = raw.get("name", raw["id"])
        kind = classify_drive_file(name, mime)
        if not matches_drive_media_filter(kind, media_filter):
            continue

        display_path = _resolve_folder_path(parents, name, folders_by_id)
        candidates.append(
            DriveFile(
                id=raw["id"],
                name=name,
                mime_type=mime,
                size=size,
                md5_checksum=md5,
                parents=parents,
                created_time=raw.get("createdTime", ""),
                modified_time=raw.get("modifiedTime", ""),
                web_view_link=raw.get("webViewLink", ""),
                media_kind=kind,
                display_path=display_path,
            )
        )

    summary.files_scanned = len(candidates)
    summary.images_scanned = sum(1 for f in candidates if f.media_kind == "image")
    summary.videos_scanned = sum(1 for f in candidates if f.media_kind == "video")
    summary.other_files_scanned = sum(1 for f in candidates if f.media_kind == "other")
    progress(
        f"Scanned {summary.files_scanned:,} eligible Drive file(s) "
        f"({summary.images_scanned:,} images, {summary.videos_scanned:,} videos, "
        f"{summary.other_files_scanned:,} other)."
    )

    # 5. Group by (size, md5Checksum) to find exact duplicates.
    by_md5: dict[tuple[int, str], list[DriveFile]] = defaultdict(list)
    for item in candidates:
        by_md5[(item.size, item.md5_checksum)].append(item)

    planned: list[tuple[DriveFile, DriveFile]] = []
    for _key, group in by_md5.items():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda f: _keeper_sort_key(f, keep_strategy))
        keeper = ordered[0]
        for dup in ordered[1:]:
            planned.append((dup, keeper))

    planned.sort(key=lambda pair: (pair[0].media_kind, pair[0].display_path))
    summary.duplicates_found = len(planned)
    if not planned:
        return summary

    # 6. Plan or execute server-side moves into the Drive `Duplicates` folder.
    dest_id_display = dup_folder_id or f"<will create '{dup_folder_name}'>"
    total = len(planned)
    started = time.monotonic()
    last_report = started

    for idx, (dup, keeper) in enumerate(planned, start=1):
        summary.bytes_reclaimable += dup.size
        rec = DriveActionRecord(
            file_id=dup.id,
            file_name=dup.name,
            file_path=dup.display_path,
            kept_file_id=keeper.id,
            kept_file_path=keeper.display_path,
            original_parents=list(dup.parents),
            destination_folder_id=dest_id_display,
            destination_folder_name=dup_folder_name,
            media_kind=dup.media_kind,
            mime_type=dup.mime_type,
            file_size=dup.size,
            md5_checksum=dup.md5_checksum,
            web_view_link=dup.web_view_link,
            kept_web_view_link=keeper.web_view_link,
            action="move",
        )

        if not dry_run:
            assert dup_folder_id is not None
            try:
                remove_parents = ",".join(dup.parents)
                kwargs: dict[str, Any] = {
                    "fileId": dup.id,
                    "addParents": dup_folder_id,
                    "fields": "id, parents",
                }
                if remove_parents:
                    kwargs["removeParents"] = remove_parents
                _execute_with_retry(service.files().update(**kwargs))
                summary.files_moved += 1
            except Exception as exc:
                rec.action = "skipped"
                rec.error = str(exc)
                summary.errors.append(f"Failed moving {dup.display_path} ({dup.id}): {exc}")

            now = time.monotonic()
            if idx == total or now - last_report >= 2.0:
                last_report = now
                rate = idx / max(0.05, now - started)
                progress(f"Moved {summary.files_moved}/{total} duplicate(s) ({rate:.1f} files/s)...")

        summary.records.append(rec)

    return summary


def write_gdrive_manifest_json(summary: DriveScanSummary, path: Path) -> Path:
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "provider": "google_drive",
        "summary": asdict(summary),
    }
    resolved.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return resolved


def write_gdrive_report_csv(summary: DriveScanSummary, path: Path) -> Path:
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "media_kind",
        "action",
        "file_name",
        "file_path",
        "kept_file_path",
        "file_size",
        "md5_checksum",
        "file_id",
        "kept_file_id",
        "destination_folder_name",
        "destination_folder_id",
        "web_view_link",
        "kept_web_view_link",
        "error",
    ]
    with resolved.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in summary.records:
            row = asdict(rec)
            row.pop("original_parents", None)
            row.pop("mime_type", None)
            writer.writerow(row)
    return resolved


def undo_gdrive_manifest(
    service: Any,
    manifest_path: Path,
    *,
    dry_run: bool = False,
    progress: ProgressCallback = _default_progress,
) -> dict[str, int | list[str]]:
    """Restore Google Drive files back to their original parent folder(s) from a manifest."""
    resolved = manifest_path.expanduser().resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))
    summary_data = data.get("summary", data)
    records = summary_data.get("records", [])

    restored = 0
    skipped = 0
    errors: list[str] = []

    for rec in records:
        if rec.get("error") or rec.get("action") != "move":
            skipped += 1
            continue
        file_id = rec["file_id"]
        orig_parents = rec.get("original_parents") or []
        dest_folder_id = rec.get("destination_folder_id")
        if not orig_parents or not dest_folder_id:
            skipped += 1
            continue

        if not dry_run:
            try:
                _execute_with_retry(
                    service.files().update(
                        fileId=file_id,
                        addParents=",".join(orig_parents),
                        removeParents=dest_folder_id,
                        fields="id, parents",
                    )
                )
            except Exception as exc:
                errors.append(f"Failed restoring {rec.get('file_path', file_id)} ({file_id}): {exc}")
                continue
        restored += 1
        if not dry_run and restored % 25 == 0:
            progress(f"Restored {restored} file(s)...")

    return {"restored": restored, "skipped": skipped, "errors": errors}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="find_gdrive_duplicates",
        description=(
            "Find exact duplicate files directly inside Google Drive (using Drive's "
            "server-side MD5 checksums — zero file downloads!) and move extra copies "
            "into a Duplicates folder inside Google Drive.\n\n"
            "Runs in DRY-RUN preview mode by default. Pass --execute to move files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--credentials",
        type=Path,
        default=DEFAULT_CREDENTIALS_PATH,
        help=f"Path to Google Cloud OAuth Desktop client JSON (default: {DEFAULT_CREDENTIALS_PATH}).",
    )
    parser.add_argument(
        "--token",
        type=Path,
        default=DEFAULT_TOKEN_PATH,
        help=f"Path to store cached OAuth token (default: {DEFAULT_TOKEN_PATH}).",
    )
    parser.add_argument(
        "--folder-id",
        default=None,
        help="Optional Google Drive folder ID to limit scanning to that folder subtree.",
    )
    parser.add_argument(
        "--folder-name",
        default=None,
        help="Optional Google Drive folder name to limit scanning to that folder subtree.",
    )
    parser.add_argument(
        "--duplicates-folder-name",
        default=DEFAULT_GDRIVE_DUPLICATES_FOLDER,
        help=f"Name of the Duplicates folder to create/reuse in Google Drive (default: '{DEFAULT_GDRIVE_DUPLICATES_FOLDER}').",
    )
    parser.add_argument(
        "--duplicates-folder-id",
        default=None,
        help="Existing Google Drive folder ID to move duplicates into (overrides --duplicates-folder-name).",
    )
    parser.add_argument(
        "--media-type",
        choices=("any", "media", "images", "videos"),
        default="any",
        help="Which file types to scan: 'any' (all Drive files, default), 'media' (images + videos), 'images', or 'videos'.",
    )
    parser.add_argument(
        "--keep",
        choices=("oldest", "shortest-path", "newest"),
        default="oldest",
        help="Which copy to keep in place: 'oldest' (default), 'shortest-path', or 'newest'.",
    )
    parser.add_argument(
        "--include-shared",
        action="store_true",
        help="Include files shared with you that you do not own (default: only files you own).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually create the Duplicates folder (if needed) and move duplicate files in Google Drive.",
    )
    parser.add_argument(
        "--undo",
        type=Path,
        metavar="MANIFEST_JSON",
        help="Restore files moved in Google Drive using a saved manifest JSON (pass --execute to apply).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write a detailed JSON manifest/report to this local path.",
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


def _print_summary(summary: DriveScanSummary, manifest_path: Path | None, csv_path: Path | None) -> None:
    mode_label = "DRY RUN (no files were moved)" if summary.dry_run else "EXECUTED"
    img_dups = sum(1 for r in summary.records if r.media_kind == "image")
    vid_dups = sum(1 for r in summary.records if r.media_kind == "video")
    oth_dups = sum(1 for r in summary.records if r.media_kind == "other")

    print("\n" + "=" * 68)
    print(f"Google Drive Duplicate Summary  [{mode_label} | {summary.media_filter} | keep={summary.keep_strategy}]")
    print("=" * 68)
    scope_desc = (
        f"{summary.scope_folder_name} ({summary.scope_folder_id})"
        if summary.scope_folder_id
        else "All of My Drive"
    )
    print(f"Scope                         : {scope_desc}")
    print(
        f"Drive files scanned           : {summary.files_scanned:,} "
        f"({summary.images_scanned:,} images, {summary.videos_scanned:,} videos, "
        f"{summary.other_files_scanned:,} other)"
    )
    print("-" * 68)
    print(
        f"Exact duplicates found        : {summary.duplicates_found:,} "
        f"({img_dups:,} images, {vid_dups:,} videos, {oth_dups:,} other)"
    )
    print(f"Drive space in duplicates     : {_format_bytes(summary.bytes_reclaimable)}")
    dest_desc = (
        f"{summary.duplicates_folder_name} ({summary.duplicates_folder_id})"
        if summary.duplicates_folder_id
        else f"{summary.duplicates_folder_name} (will be created on --execute)"
    )
    print(f"Drive Duplicates folder       : {dest_desc}")

    if not summary.dry_run:
        print("-" * 68)
        print(f"Duplicate files moved         : {summary.files_moved:,}")
    elif summary.duplicates_found > 0:
        print("-" * 68)
        sample = summary.records[:10]
        print(f"Preview of planned moves (showing {len(sample)} of {len(summary.records)}):")
        for rec in sample:
            print(f"  [{rec.media_kind} | {_format_bytes(rec.file_size)}]")
            print(f"    Keep : {rec.kept_file_path}")
            print(f"    Move : {rec.file_path}  ->  {rec.destination_folder_name}/")
        if len(summary.records) > len(sample):
            print(f"  ... and {len(summary.records) - len(sample)} more.")
        print("\nRun again with --execute to move these files in Google Drive.")

    if manifest_path:
        print(f"\nManifest JSON saved to        : {manifest_path}")
        if not summary.dry_run and summary.files_moved > 0:
            print(
                f"To undo moved files, run      : "
                f"python3 find_gdrive_duplicates.py --undo \"{manifest_path}\" --execute"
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

    def _progress(msg: str) -> None:
        if not args.quiet:
            print(f"[*] {msg}", flush=True)

    try:
        service = build_drive_service(
            credentials_path=args.credentials,
            token_path=args.token,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.undo is not None:
        dry_run_undo = not args.execute
        result = undo_gdrive_manifest(
            service,
            args.undo,
            dry_run=dry_run_undo,
            progress=_progress,
        )
        prefix = "[DRY RUN] Would restore" if dry_run_undo else "Restored"
        print(f"{prefix} {result['restored']} Google Drive file(s).")
        if dry_run_undo and result["restored"]:
            print("Pass --execute with --undo to actually restore the files.")
        errs = result["errors"]
        if isinstance(errs, list) and errs:
            print(f"Errors ({len(errs)}):")
            for err in errs:
                print(f"  - {err}")
            return 1
        return 0

    try:
        summary = run_gdrive_deduplication(
            service,
            duplicates_folder_name=args.duplicates_folder_name,
            duplicates_folder_id=args.duplicates_folder_id,
            scope_folder_id=args.folder_id,
            scope_folder_name=args.folder_name,
            media_filter=args.media_type,
            keep_strategy=args.keep,
            include_shared=args.include_shared,
            dry_run=not args.execute,
            progress=_progress,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    manifest_path: Path | None = None
    if args.report_json is not None:
        manifest_path = write_gdrive_manifest_json(summary, args.report_json)
    elif args.execute and summary.records:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        manifest_path = write_gdrive_manifest_json(
            summary,
            Path(f"gdrive_manifest_{stamp}.json"),
        )

    csv_path: Path | None = None
    if args.report_csv is not None:
        csv_path = write_gdrive_report_csv(summary, args.report_csv)

    _print_summary(summary, manifest_path, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
