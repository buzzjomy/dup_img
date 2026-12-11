"""Exact (SHA-256) and perceptual (dHash) image hashing, caching, and BK-tree search."""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Generic, TypeVar

try:
    from PIL import Image, ImageOps

    try:
        import pillow_heif  # type: ignore[import-not-found]

        pillow_heif.register_heif_opener()
    except Exception:
        pass
    HAS_PILLOW = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    HAS_PILLOW = False

HAS_SIPS = shutil.which("sips") is not None

PARTIAL_CHUNK_BYTES = 65_536  # 64 KiB
FULL_CHUNK_BYTES = 1_048_576  # 1 MiB

T = TypeVar("T")


def compute_partial_hash(
    path: Path,
    size: int | None = None,
    chunk_size: int = PARTIAL_CHUNK_BYTES,
) -> str:
    """Hash file size + first and last chunks for fast pre-filtering."""
    actual_size = size if size is not None else path.stat().st_size
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(actual_size.to_bytes(8, "little", signed=False))

    with path.open("rb") as f:
        if actual_size <= chunk_size * 2:
            hasher.update(f.read())
        else:
            hasher.update(f.read(chunk_size))
            f.seek(actual_size - chunk_size)
            hasher.update(f.read(chunk_size))
    return hasher.hexdigest()


def compute_sha256(path: Path, chunk_size: int = FULL_CHUNK_BYTES) -> str:
    """Compute the full SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _luma_grid_to_dhash(rows: list[list[float]]) -> int:
    """Convert an 8-row by 9-column grayscale luma grid into a 64-bit dHash int."""
    bits = 0
    for y in range(8):
        row = rows[y]
        for x in range(8):
            bits = (bits << 1) | (1 if row[x] > row[x + 1] else 0)
    return bits


def _dhash_via_pillow(path: Path) -> int:
    """Compute 64-bit dHash using Pillow (with EXIF orientation applied)."""
    assert Image is not None and ImageOps is not None
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    rows = [
        [float(pixels[y * 9 + x]) for x in range(9)]
        for y in range(8)
    ]
    return _luma_grid_to_dhash(rows)


def _parse_bmp_luma_grid(bmp_bytes: bytes, expected_w: int = 9, expected_h: int = 8) -> list[list[float]]:
    """Parse an uncompressed 24-bit or 32-bit BMP into an expected_h x expected_w luma grid."""
    if len(bmp_bytes) < 54 or bmp_bytes[:2] != b"BM":
        raise ValueError("Invalid BMP header returned by sips")

    pixel_offset = struct.unpack_from("<I", bmp_bytes, 10)[0]
    _dib_size, width, raw_height, _planes, bpp, compression = struct.unpack_from(
        "<IiiHHI", bmp_bytes, 14
    )
    height = abs(raw_height)
    top_down = raw_height < 0

    if width != expected_w or height != expected_h:
        raise ValueError(f"Unexpected BMP dimensions {width}x{height} (expected {expected_w}x{expected_h})")
    if compression != 0 or bpp not in (24, 32):
        raise ValueError(f"Unsupported BMP encoding: bpp={bpp}, compression={compression}")

    bytes_per_pixel = bpp // 8
    row_stride = ((width * bytes_per_pixel + 3) // 4) * 4

    rows: list[list[float]] = []
    for y in range(height):
        src_y = y if top_down else (height - 1 - y)
        row_start = pixel_offset + src_y * row_stride
        row_luma: list[float] = []
        for x in range(width):
            px = row_start + x * bytes_per_pixel
            b = bmp_bytes[px]
            g = bmp_bytes[px + 1]
            r = bmp_bytes[px + 2]
            # Rec.601 luma matching Pillow's RGB -> "L" conversion.
            row_luma.append(0.299 * r + 0.587 * g + 0.114 * b)
        rows.append(row_luma)
    return rows


def _dhash_via_sips(path: Path) -> int:
    """Compute 64-bit dHash using macOS built-in `sips` (supports HEIC/RAW/JPG/PNG/etc.)."""
    if not HAS_SIPS:
        raise RuntimeError(
            "Perceptual hashing requires either Pillow (`pip install Pillow pillow-heif`) "
            "or macOS `sips`."
        )
    fd, tmp_name = tempfile.mkstemp(prefix="dup_img_", suffix=".bmp")
    os.close(fd)
    try:
        proc = subprocess.run(
            ["sips", "-z", "8", "9", "-s", "format", "bmp", str(path), "--out", tmp_name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"sips failed for {path.name}: {err}")
        bmp_bytes = Path(tmp_name).read_bytes()
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"sips timed out after 30s for {path.name}") from exc
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass

    rows = _parse_bmp_luma_grid(bmp_bytes, expected_w=9, expected_h=8)
    return _luma_grid_to_dhash(rows)


def compute_dhash(path: Path) -> int:
    """Compute a 64-bit difference hash (dHash) for visual duplicate detection."""
    if HAS_PILLOW:
        try:
            return _dhash_via_pillow(path)
        except Exception:
            if HAS_SIPS:
                return _dhash_via_sips(path)
            raise
    return _dhash_via_sips(path)


def format_dhash(value: int) -> str:
    """Format a 64-bit dHash integer as a 16-character lowercase hex string."""
    return f"{value:016x}"


def hamming_distance(a: int, b: int) -> int:
    """Compute bit-level Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


class _BKNode(Generic[T]):
    __slots__ = ("hash_value", "items", "children")

    def __init__(self, hash_value: int, item: T) -> None:
        self.hash_value = hash_value
        self.items: list[T] = [item]
        self.children: dict[int, _BKNode[T]] = {}


class BKTree(Generic[T]):
    """Burkhard-Keller tree for fast exact nearest-neighbor search in Hamming space."""

    def __init__(self) -> None:
        self._root: _BKNode[T] | None = None

    def add(self, hash_value: int, item: T) -> None:
        if self._root is None:
            self._root = _BKNode(hash_value, item)
            return
        node = self._root
        while True:
            dist = hamming_distance(hash_value, node.hash_value)
            if dist == 0:
                node.items.append(item)
                return
            child = node.children.get(dist)
            if child is None:
                node.children[dist] = _BKNode(hash_value, item)
                return
            node = child

    def search(self, query_hash: int, max_distance: int) -> list[tuple[int, T]]:
        """Return all `(distance, item)` pairs within `max_distance`, sorted by distance."""
        if self._root is None:
            return []
        matches: list[tuple[int, T]] = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            dist = hamming_distance(query_hash, node.hash_value)
            if dist <= max_distance:
                for item in node.items:
                    matches.append((dist, item))
            low = dist - max_distance
            high = dist + max_distance
            for edge_dist, child in node.children.items():
                if low <= edge_dist <= high:
                    stack.append(child)
        matches.sort(key=lambda pair: pair[0])
        return matches


class HashCache:
    """Thread-safe persistent SQLite cache keyed by (path, size, mtime_ns)."""

    def __init__(self, db_path: Path | None) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                str(db_path),
                timeout=30.0,
                check_same_thread=False,
            )
            self._conn.execute("PRAGMA busy_timeout = 30000")
            try:
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            except sqlite3.OperationalError:
                pass
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_hashes (
                    path TEXT PRIMARY KEY,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT,
                    dhash TEXT,
                    video_fp TEXT
                )
                """
            )
            # Seamless schema migration for caches created before video_fp existed.
            cols = {
                row[1]
                for row in self._conn.execute("PRAGMA table_info(file_hashes)").fetchall()
            }
            if "video_fp" not in cols:
                self._conn.execute("ALTER TABLE file_hashes ADD COLUMN video_fp TEXT")
            self._conn.commit()

    @staticmethod
    def _key(path: Path) -> str:
        return str(path.resolve())

    def load_sha256_map(self) -> dict[str, tuple[int, int, str]]:
        """Bulk-load all cached SHA-256 entries in a single query (avoids per-file SQLite/resolve overhead)."""
        if self._conn is None:
            return {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT path, size, mtime_ns, sha256 FROM file_hashes WHERE sha256 IS NOT NULL"
            ).fetchall()
        return {row[0]: (row[1], row[2], row[3]) for row in rows}

    def load_dhash_map(self) -> dict[str, tuple[int, int, int]]:
        """Bulk-load all cached image dHash entries in a single query."""
        if self._conn is None:
            return {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT path, size, mtime_ns, dhash FROM file_hashes WHERE dhash IS NOT NULL"
            ).fetchall()
        out: dict[str, tuple[int, int, int]] = {}
        for path_str, size, mtime_ns, dhash_hex in rows:
            try:
                out[path_str] = (size, mtime_ns, int(dhash_hex, 16))
            except ValueError:
                pass
        return out

    def load_video_fp_map(self) -> dict[str, tuple[int, int, str]]:
        """Bulk-load all cached video fingerprint entries in a single query."""
        if self._conn is None:
            return {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT path, size, mtime_ns, video_fp FROM file_hashes WHERE video_fp IS NOT NULL"
            ).fetchall()
        return {row[0]: (row[1], row[2], row[3]) for row in rows}

    def get_sha256(self, path: Path, size: int, mtime_ns: int) -> str | None:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT sha256 FROM file_hashes WHERE path = ? AND size = ? AND mtime_ns = ?",
                (self._key(path), size, mtime_ns),
            ).fetchone()
            return row[0] if row and row[0] else None

    def set_sha256(self, path: Path, size: int, mtime_ns: int, sha256: str) -> None:
        if self._conn is None:
            return
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO file_hashes (path, size, mtime_ns, sha256, dhash, video_fp)
                    VALUES (?, ?, ?, ?, NULL, NULL)
                    ON CONFLICT(path) DO UPDATE SET
                        size = excluded.size,
                        mtime_ns = excluded.mtime_ns,
                        sha256 = excluded.sha256,
                        dhash = CASE
                            WHEN file_hashes.size = excluded.size AND file_hashes.mtime_ns = excluded.mtime_ns
                            THEN file_hashes.dhash
                            ELSE NULL
                        END,
                        video_fp = CASE
                            WHEN file_hashes.size = excluded.size AND file_hashes.mtime_ns = excluded.mtime_ns
                            THEN file_hashes.video_fp
                            ELSE NULL
                        END
                    """,
                    (self._key(path), size, mtime_ns, sha256),
                )
            except sqlite3.OperationalError:
                pass

    def get_dhash(self, path: Path, size: int, mtime_ns: int) -> int | None:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT dhash FROM file_hashes WHERE path = ? AND size = ? AND mtime_ns = ?",
                (self._key(path), size, mtime_ns),
            ).fetchone()
            return int(row[0], 16) if row and row[0] else None

    def set_dhash(self, path: Path, size: int, mtime_ns: int, dhash_int: int) -> None:
        if self._conn is None:
            return
        dhash_hex = format_dhash(dhash_int)
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO file_hashes (path, size, mtime_ns, sha256, dhash, video_fp)
                    VALUES (?, ?, ?, NULL, ?, NULL)
                    ON CONFLICT(path) DO UPDATE SET
                        size = excluded.size,
                        mtime_ns = excluded.mtime_ns,
                        dhash = excluded.dhash,
                        sha256 = CASE
                            WHEN file_hashes.size = excluded.size AND file_hashes.mtime_ns = excluded.mtime_ns
                            THEN file_hashes.sha256
                            ELSE NULL
                        END,
                        video_fp = CASE
                            WHEN file_hashes.size = excluded.size AND file_hashes.mtime_ns = excluded.mtime_ns
                            THEN file_hashes.video_fp
                            ELSE NULL
                        END
                    """,
                    (self._key(path), size, mtime_ns, dhash_hex),
                )
            except sqlite3.OperationalError:
                pass

    def get_video_fp(self, path: Path, size: int, mtime_ns: int) -> str | None:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT video_fp FROM file_hashes WHERE path = ? AND size = ? AND mtime_ns = ?",
                (self._key(path), size, mtime_ns),
            ).fetchone()
            return row[0] if row and row[0] else None

    def set_video_fp(self, path: Path, size: int, mtime_ns: int, video_fp: str) -> None:
        if self._conn is None:
            return
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO file_hashes (path, size, mtime_ns, sha256, dhash, video_fp)
                    VALUES (?, ?, ?, NULL, NULL, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        size = excluded.size,
                        mtime_ns = excluded.mtime_ns,
                        video_fp = excluded.video_fp,
                        sha256 = CASE
                            WHEN file_hashes.size = excluded.size AND file_hashes.mtime_ns = excluded.mtime_ns
                            THEN file_hashes.sha256
                            ELSE NULL
                        END,
                        dhash = CASE
                            WHEN file_hashes.size = excluded.size AND file_hashes.mtime_ns = excluded.mtime_ns
                            THEN file_hashes.dhash
                            ELSE NULL
                        END
                    """,
                    (self._key(path), size, mtime_ns, video_fp),
                )
            except sqlite3.OperationalError:
                pass

    def commit(self) -> None:
        if self._conn is not None:
            with self._lock:
                try:
                    self._conn.commit()
                except sqlite3.OperationalError:
                    pass

    def close(self) -> None:
        if self._conn is not None:
            with self._lock:
                try:
                    self._conn.commit()
                except sqlite3.OperationalError:
                    pass
                self._conn.close()
                self._conn = None

    def __enter__(self) -> HashCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
