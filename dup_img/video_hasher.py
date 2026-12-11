"""Perceptual (visual) video fingerprinting for macOS.

Computes a multi-frame 64-bit dHash fingerprint (frames sampled at 20%, 50%,
and 80% of duration, plus video duration) to detect re-encoded, resized, or
format-converted video duplicates (e.g. .MOV vs .MP4, HEVC vs H.264).

Backend selection (automatic):
1. Native macOS AVFoundation helper compiled once via `clang` (hardware
   accelerated via VideoToolbox; zero third-party installs; covers MOV/MP4/M4V/HEVC/H.264).
2. `ffmpeg` + `ffprobe` if installed on PATH (covers MKV/AVI/WebM/WMV/FLV/MTS too).
3. macOS `qlmanage` thumbnail fallback if needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from .hasher import compute_dhash, format_dhash, hamming_distance

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
HAS_CLANG = shutil.which("clang") is not None
HAS_QLMANAGE = shutil.which("qlmanage") is not None

# Containers that macOS AVFoundation handles natively with hardware decoding.
_AVFOUNDATION_EXTENSIONS: frozenset[str] = frozenset(
    {".mov", ".mp4", ".m4v", ".3gp", ".3g2"}
)

_SAMPLE_FRACTIONS: tuple[float, ...] = (0.2, 0.5, 0.8)

_HELPER_CACHE_DIR = Path("~/.cache/dup_img").expanduser()
_COMPILE_LOCK = threading.Lock()
_COMPILED_HELPER_PATH: Path | None = None
_COMPILE_FAILED = False

# Small native macOS Objective-C tool using AVFoundation + CoreGraphics to
# extract video duration and 3 sampled 64-bit dHashes (at 20%, 50%, 80%).
_OBJC_VIDEO_DHASH_SOURCE = r"""
#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <math.h>
#import <stdint.h>
#import <stdio.h>

static BOOL cgImageToDHash(CGImageRef image, uint64_t *outHash) {
    const size_t width = 9;
    const size_t height = 8;
    uint8_t pixels[72] = {0};
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    if (!cs) return NO;
    CGContextRef ctx = CGBitmapContextCreate(
        pixels,
        width,
        height,
        8,
        width,
        cs,
        kCGImageAlphaNone
    );
    CGColorSpaceRelease(cs);
    if (!ctx) return NO;

    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), image);
    CGContextRelease(ctx);

    uint64_t bits = 0;
    for (size_t y = 0; y < height; y++) {
        size_t row = y * width;
        for (size_t x = 0; x < width - 1; x++) {
            bits = (bits << 1) | (pixels[row + x] > pixels[row + x + 1] ? 1ULL : 0ULL);
        }
    }
    *outHash = bits;
    return YES;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: video_dhash <video_path>\n");
            return 2;
        }
        NSString *path = [NSString stringWithUTF8String:argv[1]];
        NSURL *url = [NSURL fileURLWithPath:path];
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:nil];

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        CMTime durTime = [asset duration];
        double duration = CMTimeGetSeconds(durTime);
        double validDuration = (isfinite(duration) && duration > 0.0) ? duration : 0.0;

        AVAssetImageGenerator *gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        gen.appliesPreferredTrackTransform = YES;
        gen.maximumSize = CGSizeMake(128, 128);
        CMTime tol = CMTimeMakeWithSeconds(0.5, 600);
        gen.requestedTimeToleranceBefore = tol;
        gen.requestedTimeToleranceAfter = tol;

        double fractions[3] = {0.2, 0.5, 0.8};
        int count = (validDuration > 0.3) ? 3 : 1;
        if (count == 1) fractions[0] = 0.0;

        NSMutableArray<NSString *> *hashes = [NSMutableArray arrayWithCapacity:3];
        for (int i = 0; i < count; i++) {
            double sec = validDuration * fractions[i];
            if (sec < 0.0) sec = 0.0;
            CMTime t = CMTimeMakeWithSeconds(sec, 600);
            NSError *err = nil;
            CGImageRef img = [gen copyCGImageAtTime:t actualTime:NULL error:&err];
            if (img) {
                uint64_t h = 0;
                if (cgImageToDHash(img, &h)) {
                    [hashes addObject:[NSString stringWithFormat:@"%016llx", h]];
                }
                CGImageRelease(img);
            }
        }

        if (hashes.count == 0) {
            NSError *err = nil;
            CGImageRef img = [gen copyCGImageAtTime:kCMTimeZero actualTime:NULL error:&err];
            if (img) {
                uint64_t h = 0;
                if (cgImageToDHash(img, &h)) {
                    [hashes addObject:[NSString stringWithFormat:@"%016llx", h]];
                }
                CGImageRelease(img);
            }
        }
#pragma clang diagnostic pop

        if (hashes.count == 0) {
            fprintf(stderr, "Could not extract any frames from video.\n");
            return 1;
        }

        NSDictionary *payload = @{
            @"duration": (validDuration > 0.0) ? @(validDuration) : [NSNull null],
            @"hashes": hashes,
        };
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        if (!jsonData) return 1;
        fwrite(jsonData.bytes, 1, jsonData.length, stdout);
        fputc('\n', stdout);
    }
    return 0;
}
"""


@dataclass(frozen=True)
class VideoFingerprint:
    """Multi-frame perceptual fingerprint of a video file."""

    duration_sec: float | None
    frame_hashes: tuple[int, ...]

    @property
    def center_hash(self) -> int:
        """Return the middle sampled frame hash (used for BK-tree indexing)."""
        return self.frame_hashes[len(self.frame_hashes) // 2]

    def serialize(self) -> str:
        dur = "" if self.duration_sec is None else f"{self.duration_sec:.2f}"
        hashes = ",".join(format_dhash(h) for h in self.frame_hashes)
        return f"{dur}:{hashes}"

    @classmethod
    def deserialize(cls, text: str) -> VideoFingerprint:
        dur_str, _, hash_str = text.partition(":")
        duration = float(dur_str) if dur_str else None
        hashes = tuple(int(part, 16) for part in hash_str.split(",") if part)
        if not hashes:
            raise ValueError(f"Invalid serialized VideoFingerprint: {text!r}")
        return cls(duration_sec=duration, frame_hashes=hashes)


def has_video_visual_backend() -> bool:
    """Return True if at least one visual video hashing backend is available."""
    return HAS_FFMPEG or HAS_CLANG or HAS_QLMANAGE


def describe_video_visual_backend() -> str:
    """Return a human-readable description of active video visual hashing backends."""
    parts: list[str] = []
    if HAS_CLANG:
        parts.append("macOS AVFoundation")
    if HAS_FFMPEG:
        parts.append("ffmpeg")
    if not parts and HAS_QLMANAGE:
        parts.append("macOS QuickLook (qlmanage)")
    return " + ".join(parts) if parts else "none"


def probe_mp4_duration(path: Path) -> float | None:
    """Fast pure-Python duration reader for MP4/MOV/M4V via the `moov/mvhd` atom.

    Seeks directly past `mdat` boxes in O(1) without decoding any video frames,
    returning duration in seconds or None if not an ISO-BMFF/QuickTime container.
    """
    if path.suffix.lower() not in _AVFOUNDATION_EXTENSIONS:
        return None
    try:
        file_size = path.stat().st_size
        with path.open("rb") as f:
            pos = 0
            # Scan top-level atoms for `moov`
            moov_start = None
            moov_end = None
            for _ in range(128):
                if pos + 8 > file_size:
                    break
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                size, box_type = struct.unpack(">I4s", hdr)
                header_len = 8
                if size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    size = struct.unpack(">Q", ext)[0]
                    header_len = 16
                elif size == 0:
                    size = file_size - pos
                if size < header_len:
                    break
                if box_type == b"moov":
                    moov_start = pos + header_len
                    moov_end = min(file_size, pos + size)
                    break
                pos += size

            if moov_start is None or moov_end is None:
                return None

            # Scan child atoms inside `moov` for `mvhd`
            cpos = moov_start
            for _ in range(256):
                if cpos + 8 > moov_end:
                    break
                f.seek(cpos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                size, box_type = struct.unpack(">I4s", hdr)
                header_len = 8
                if size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    size = struct.unpack(">Q", ext)[0]
                    header_len = 16
                elif size == 0:
                    size = moov_end - cpos
                if size < header_len:
                    break
                if box_type == b"mvhd":
                    payload = f.read(32)
                    if len(payload) < 20:
                        return None
                    version = payload[0]
                    if version == 0:
                        timescale, duration = struct.unpack_from(">II", payload, 12)
                    elif version == 1 and len(payload) >= 32:
                        timescale, duration = struct.unpack_from(">IQ", payload, 20)
                    else:
                        return None
                    if timescale > 0 and duration > 0:
                        return float(duration) / float(timescale)
                    return None
                cpos += size
    except OSError:
        return None
    return None


def is_duration_compatible(
    dur_a: float,
    dur_b: float,
    *,
    duration_tolerance_ratio: float = 0.05,
    min_duration_tolerance_sec: float = 2.0,
) -> bool:
    """Return True if two positive video durations are close enough to be duplicates."""
    max_dur = max(dur_a, dur_b)
    allowed_diff = max(min_duration_tolerance_sec, max_dur * duration_tolerance_ratio)
    return abs(dur_a - dur_b) <= allowed_diff


def video_fingerprint_distance(
    a: VideoFingerprint,
    b: VideoFingerprint,
    *,
    duration_tolerance_ratio: float = 0.05,
    min_duration_tolerance_sec: float = 2.0,
) -> int | None:
    """Return mean per-frame Hamming distance, or None if durations are incompatible."""
    if (
        a.duration_sec is not None
        and b.duration_sec is not None
        and a.duration_sec > 0
        and b.duration_sec > 0
    ):
        if not is_duration_compatible(
            a.duration_sec,
            b.duration_sec,
            duration_tolerance_ratio=duration_tolerance_ratio,
            min_duration_tolerance_sec=min_duration_tolerance_sec,
        ):
            return None

    if len(a.frame_hashes) == len(b.frame_hashes):
        total = sum(hamming_distance(x, y) for x, y in zip(a.frame_hashes, b.frame_hashes))
        return round(total / len(a.frame_hashes))

    # Fallback when one video has fewer frames (e.g. qlmanage 1-frame fallback)
    return hamming_distance(a.center_hash, b.center_hash)


def _ensure_avfoundation_helper(cache_dir: Path | None = None) -> Path:
    """Compile the small AVFoundation Objective-C helper once and cache the binary."""
    global _COMPILED_HELPER_PATH, _COMPILE_FAILED
    if _COMPILED_HELPER_PATH is not None and _COMPILED_HELPER_PATH.exists():
        return _COMPILED_HELPER_PATH
    if _COMPILE_FAILED:
        raise RuntimeError("AVFoundation helper previously failed to compile")

    with _COMPILE_LOCK:
        if _COMPILED_HELPER_PATH is not None and _COMPILED_HELPER_PATH.exists():
            return _COMPILED_HELPER_PATH
        if _COMPILE_FAILED:
            raise RuntimeError("AVFoundation helper previously failed to compile")

        source_hash = hashlib.sha256(_OBJC_VIDEO_DHASH_SOURCE.encode("utf-8")).hexdigest()[:12]
        target_dir = cache_dir or _HELPER_CACHE_DIR
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            bin_path = target_dir / f"video_dhash_{source_hash}"
        except OSError:
            target_dir = Path(tempfile.gettempdir()) / "dup_img_bin"
            target_dir.mkdir(parents=True, exist_ok=True)
            bin_path = target_dir / f"video_dhash_{source_hash}"

        if bin_path.exists() and os.access(bin_path, os.X_OK):
            _COMPILED_HELPER_PATH = bin_path
            return bin_path

        with tempfile.TemporaryDirectory(prefix="dup_img_avf_") as tmp:
            src_file = Path(tmp) / "video_dhash.m"
            tmp_bin = Path(tmp) / "video_dhash"
            src_file.write_text(_OBJC_VIDEO_DHASH_SOURCE, encoding="utf-8")
            proc = subprocess.run(
                [
                    "clang",
                    "-O2",
                    "-fobjc-arc",
                    str(src_file),
                    "-framework",
                    "Foundation",
                    "-framework",
                    "AVFoundation",
                    "-framework",
                    "CoreMedia",
                    "-framework",
                    "CoreGraphics",
                    "-o",
                    str(tmp_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                _COMPILE_FAILED = True
                err = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"Failed compiling AVFoundation helper: {err}")
            try:
                shutil.copy2(tmp_bin, bin_path)
                os.chmod(bin_path, 0o755)
            except OSError:
                fallback_dir = Path(tempfile.gettempdir()) / "dup_img_bin"
                fallback_dir.mkdir(parents=True, exist_ok=True)
                bin_path = fallback_dir / f"video_dhash_{source_hash}"
                shutil.copy2(tmp_bin, bin_path)
                os.chmod(bin_path, 0o755)

        _COMPILED_HELPER_PATH = bin_path
        return bin_path


def _fingerprint_via_avfoundation(
    path: Path,
    helper_cache_dir: Path | None = None,
) -> VideoFingerprint:
    helper = _ensure_avfoundation_helper(helper_cache_dir)
    try:
        proc = subprocess.run(
            [str(helper), str(path)],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"AVFoundation timed out after 45s for {path.name}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"AVFoundation failed for {path.name}: {err}")
    data = json.loads(proc.stdout.strip())
    duration = data.get("duration")
    hashes = tuple(int(h, 16) for h in data.get("hashes", []))
    if not hashes:
        raise RuntimeError(f"AVFoundation extracted no frames for {path.name}")
    return VideoFingerprint(
        duration_sec=float(duration) if duration is not None else None,
        frame_hashes=hashes,
    )


def _raw_gray_9x8_to_dhash(raw_bytes: bytes) -> int:
    if len(raw_bytes) < 72:
        raise ValueError(f"Expected 72 grayscale bytes, got {len(raw_bytes)}")
    bits = 0
    for y in range(8):
        offset = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if raw_bytes[offset + x] > raw_bytes[offset + x + 1] else 0)
    return bits


def _probe_duration_ffprobe(path: Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    try:
        val = float(proc.stdout.strip())
        return val if val > 0 else None
    except ValueError:
        return None


def _fingerprint_via_ffmpeg(path: Path) -> VideoFingerprint:
    duration = _probe_duration_ffprobe(path)
    timestamps = (
        [duration * f for f in _SAMPLE_FRACTIONS]
        if (duration is not None and duration > 0.3)
        else [0.0]
    )

    hashes: list[int] = []
    for ts in timestamps:
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=9:8,format=gray",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            continue
        if proc.returncode == 0 and len(proc.stdout) >= 72:
            hashes.append(_raw_gray_9x8_to_dhash(proc.stdout[:72]))

    if not hashes:
        raise RuntimeError(f"ffmpeg could not extract any frames from {path.name}")
    return VideoFingerprint(duration_sec=duration, frame_hashes=tuple(hashes))


def _fingerprint_via_qlmanage(path: Path) -> VideoFingerprint:
    with tempfile.TemporaryDirectory(prefix="dup_img_ql_") as tmp:
        try:
            proc = subprocess.run(
                ["qlmanage", "-t", "-s", "128", "-o", tmp, str(path)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"qlmanage timed out after 15s for {path.name}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"qlmanage failed for {path.name}: {err}")
        thumbs = list(Path(tmp).glob("*.png"))
        if not thumbs:
            raise RuntimeError(f"qlmanage produced no thumbnail for {path.name}")
        dhash = compute_dhash(thumbs[0])
    return VideoFingerprint(duration_sec=None, frame_hashes=(dhash,))


def compute_video_fingerprint(
    path: Path,
    *,
    helper_cache_dir: Path | None = None,
) -> VideoFingerprint:
    """Compute a perceptual VideoFingerprint using the best available macOS backend."""
    ext = path.suffix.lower()
    errors: list[str] = []

    # Prefer AVFoundation for Apple-native containers (hardware decoded), ffmpeg for others.
    prefer_avfoundation = HAS_CLANG and (ext in _AVFOUNDATION_EXTENSIONS or not HAS_FFMPEG)

    if prefer_avfoundation:
        try:
            return _fingerprint_via_avfoundation(path, helper_cache_dir=helper_cache_dir)
        except Exception as exc:
            errors.append(str(exc))
        if HAS_FFMPEG:
            try:
                return _fingerprint_via_ffmpeg(path)
            except Exception as exc:
                errors.append(str(exc))
    else:
        if HAS_FFMPEG:
            try:
                return _fingerprint_via_ffmpeg(path)
            except Exception as exc:
                errors.append(str(exc))
        if HAS_CLANG:
            try:
                return _fingerprint_via_avfoundation(path, helper_cache_dir=helper_cache_dir)
            except Exception as exc:
                errors.append(str(exc))

    if HAS_QLMANAGE:
        try:
            return _fingerprint_via_qlmanage(path)
        except Exception as exc:
            errors.append(str(exc))

    hint = "" if HAS_FFMPEG else " (Tip: install ffmpeg via `brew install ffmpeg` for MKV/AVI/WebM support.)"
    raise RuntimeError(f"Could not visually hash video {path.name}: {'; '.join(errors)}{hint}")
