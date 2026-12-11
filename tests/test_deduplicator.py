"""Automated tests for dup_img."""

from __future__ import annotations

import os
import sqlite3
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dup_img import cli
from dup_img.deduplicator import (
    run_deduplication,
    run_within_deduplication,
    undo_from_manifest,
    write_manifest_json,
    write_report_csv,
)
from dup_img.hasher import BKTree, HashCache, compute_dhash, hamming_distance
from dup_img.photos_library import AlbumUpdateResult, scan_photos_library
from dup_img.video_hasher import (
    HAS_CLANG,
    VideoFingerprint,
    _ensure_avfoundation_helper,
    probe_mp4_duration,
    video_fingerprint_distance,
)


def _make_bmp(path: Path, width: int, height: int, pattern: str) -> None:
    """Create a valid 24-bit uncompressed BMP with a distinct visual pattern."""
    row_pad = (4 - ((width * 3) % 4)) % 4
    pixel_rows = bytearray()
    for y in range(height):
        for x in range(width):
            if pattern == "gradient_h":
                # Non-monotonic wave + gradient so dHash has a rich mix of 0 and 1 bits
                nx = x / max(1, width - 1)
                ny = y / max(1, height - 1)
                r = int((abs(nx - 0.35) * 1.4) * 255) % 256
                g = int((abs(ny - 0.6) * 1.6) * 255) % 256
                b = int((nx * (1.0 - ny)) * 255) % 256
            elif pattern == "gradient_v_invert":
                r = int(((height - 1 - y) / max(1, height - 1)) * 255)
                g = int(((width - 1 - x) / max(1, width - 1)) * 255)
                b = 200
            elif pattern == "checker":
                block = ((x // max(1, width // 8)) + (y // max(1, height // 8))) % 2
                val = 240 if block == 0 else 15
                r = g = b = val
            else:
                r = (x * 7) % 256
                g = (y * 11) % 256
                b = ((x + y) * 5) % 256
            pixel_rows.extend((b, g, r))
        pixel_rows.extend(b"\x00" * row_pad)

    file_size = 54 + len(pixel_rows)
    file_hdr = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    dib_hdr = struct.pack(
        "<IiiHHIIIIII",
        40,
        width,
        -height,  # top-down
        1,
        24,
        0,
        len(pixel_rows),
        2835,
        2835,
        0,
        0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(file_hdr + dib_hdr + bytes(pixel_rows))


def _create_mock_photos_library(
    lib_dir: Path,
    *,
    matching_bytes: bytes,
    unique_bytes: bytes,
    trashed_bytes: bytes,
) -> dict[str, str]:
    """Create a realistic mock `.photoslibrary` bundle with Photos.sqlite and originals/."""
    uuids = {
        "match": "11111111-2222-3333-4444-555555555555",
        "unique": "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
        "trashed": "99999999-8888-7777-6666-555555555555",
        "cloud_only": "12345678-1234-1234-1234-1234567890AB",
    }

    originals = lib_dir / "originals"
    (originals / "1").mkdir(parents=True, exist_ok=True)
    (originals / "A").mkdir(parents=True, exist_ok=True)
    (originals / "9").mkdir(parents=True, exist_ok=True)

    (originals / "1" / f"{uuids['match']}.jpg").write_bytes(matching_bytes)
    (originals / "A" / f"{uuids['unique']}.jpg").write_bytes(unique_bytes)
    (originals / "9" / f"{uuids['trashed']}.jpg").write_bytes(trashed_bytes)

    db_path = lib_dir / "database" / "Photos.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE ZASSET (
            Z_PK INTEGER PRIMARY KEY,
            ZUUID TEXT,
            ZDIRECTORY TEXT,
            ZFILENAME TEXT,
            ZTRASHEDSTATE INTEGER,
            ZKIND INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE ZADDITIONALASSETATTRIBUTES (
            Z_PK INTEGER PRIMARY KEY,
            ZASSET INTEGER,
            ZORIGINALFILENAME TEXT
        )
        """
    )
    rows = [
        (1, uuids["match"], "1", f"{uuids['match']}.jpg", 0, 0, "IMG_VACATION.JPG"),
        (2, uuids["unique"], "A", f"{uuids['unique']}.jpg", 0, 0, "IMG_LOCAL_ONLY.JPG"),
        (3, uuids["trashed"], "9", f"{uuids['trashed']}.jpg", 1, 0, "IMG_TRASHED.JPG"),
        (4, uuids["cloud_only"], "1", f"{uuids['cloud_only']}.jpg", 0, 0, "IMG_ICLOUD.JPG"),
    ]
    for pk, uuid_val, directory, fname, trashed, kind, orig_name in rows:
        conn.execute(
            "INSERT INTO ZASSET VALUES (?, ?, ?, ?, ?, ?)",
            (pk, uuid_val, directory, fname, trashed, kind),
        )
        conn.execute(
            "INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (?, ?, ?)",
            (pk, pk, orig_name),
        )
    conn.commit()
    conn.close()
    return uuids


class DeduplicatorTests(unittest.TestCase):
    def test_exact_dedup_dry_run_execute_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "ExternalDrive"
            mac_dir = root / "MacPictures"
            dups_dir = mac_dir / "Duplicates"  # Deliberately nested inside mac_dir!

            ext_dir.mkdir()
            mac_dir.mkdir()

            dup_bytes = b"\xff\xd8\xff\xe0" + b"SHARED_IMAGE_DATA" * 4000
            mac_internal_dup = b"\xff\xd8\xff\xe0" + b"MAC_ONLY_DUPLICATE" * 3000
            unique_ext = b"\xff\xd8\xff\xe0" + b"EXTERNAL_ONLY" * 2000

            # External drive files
            (ext_dir / "backup" / "holiday.jpg").parent.mkdir(parents=True)
            (ext_dir / "backup" / "holiday.jpg").write_bytes(dup_bytes)
            (ext_dir / "ext_only.jpg").write_bytes(unique_ext)

            # Mac files:
            # 1) Exact match to external drive
            mac_match = mac_dir / "2025" / "holiday_copy.jpg"
            mac_match.parent.mkdir(parents=True)
            mac_match.write_bytes(dup_bytes)

            # 2) Two identical images on Mac only (NOT on external drive) -> must stay untouched!
            mac_local_1 = mac_dir / "local_a.jpg"
            mac_local_2 = mac_dir / "local_b.jpg"
            mac_local_1.write_bytes(mac_internal_dup)
            mac_local_2.write_bytes(mac_internal_dup)

            # 3) AppleDouble junk file matching size -> must be ignored!
            (mac_dir / "._holiday_copy.jpg").write_bytes(dup_bytes)

            # Dry run first
            dry_summary = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                dry_run=True,
                cache_path=root / "cache.sqlite",
            )
            self.assertEqual(dry_summary.exact_matches_found, 1)
            self.assertEqual(dry_summary.files_moved, 0)
            self.assertTrue(mac_match.exists())
            self.assertFalse(dups_dir.exists())

            # Execute move
            exec_summary = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                dry_run=False,
                cache_path=root / "cache.sqlite",
            )
            self.assertEqual(exec_summary.exact_matches_found, 1)
            self.assertEqual(exec_summary.files_moved, 1)
            self.assertFalse(mac_match.exists())
            expected_moved = dups_dir / "2025" / "holiday_copy.jpg"
            self.assertTrue(expected_moved.exists())
            self.assertEqual(expected_moved.read_bytes(), dup_bytes)

            # Mac-only duplicates must NOT be touched
            self.assertTrue(mac_local_1.exists())
            self.assertTrue(mac_local_2.exists())
            # External drive file must NEVER be touched
            self.assertTrue((ext_dir / "backup" / "holiday.jpg").exists())

            # Write manifest & CSV report, then re-run (should find 0 now because duplicates_dir is excluded!)
            manifest = write_manifest_json(exec_summary, dups_dir / "manifest.json")
            csv_file = write_report_csv(exec_summary, dups_dir / "report.csv")
            self.assertTrue(manifest.exists())
            self.assertTrue(csv_file.exists())

            rescan = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                dry_run=True,
            )
            self.assertEqual(rescan.exact_matches_found, 0)

            # Undo dry-run does not restore yet
            undo_dry = undo_from_manifest(manifest, dry_run=True)
            self.assertEqual(undo_dry["restored"], 1)
            self.assertFalse(mac_match.exists())

            # Undo execute restores the file cleanly
            undo_exec = undo_from_manifest(manifest, dry_run=False)
            self.assertEqual(undo_exec["restored"], 1)
            self.assertEqual(undo_exec["errors"], [])
            self.assertTrue(mac_match.exists())
            self.assertFalse(expected_moved.exists())

    def test_collision_avoidance_and_overlap_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "Ext"
            mac_dir = root / "Mac"
            dups_dir = root / "Duplicates"
            ext_dir.mkdir()
            mac_dir.mkdir()
            dups_dir.mkdir()

            payload = b"COLLISION_TEST_PAYLOAD" * 500
            (ext_dir / "photo.png").write_bytes(payload)
            (mac_dir / "photo.png").write_bytes(payload)
            # Pre-existing file with the same name in Duplicates folder!
            existing = dups_dir / "photo.png"
            existing.write_bytes(b"PRE_EXISTING_FILE")

            summary = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                dry_run=False,
            )
            self.assertEqual(summary.files_moved, 1)
            self.assertEqual(existing.read_bytes(), b"PRE_EXISTING_FILE")
            self.assertTrue((dups_dir / "photo_dup1.png").exists())
            self.assertEqual((dups_dir / "photo_dup1.png").read_bytes(), payload)

            # Overlapping external & mac directories must be rejected
            with self.assertRaises(ValueError):
                run_deduplication(
                    external_dirs=[mac_dir],
                    mac_dirs=[mac_dir],
                    duplicates_dir=dups_dir,
                    dry_run=True,
                )

    def test_visual_perceptual_matching_and_bktree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "Ext"
            mac_dir = root / "Mac"
            dups_dir = root / "Dups"

            # Create a 64x64 gradient image on the external drive
            ext_img = ext_dir / "sunset.bmp"
            _make_bmp(ext_img, 64, 64, "gradient_h")

            # Create a resized/re-encoded JPEG version on the Mac (different size & bytes!)
            mac_tmp_bmp = root / "sunset_small.bmp"
            _make_bmp(mac_tmp_bmp, 48, 48, "gradient_h")
            mac_similar = mac_dir / "sunset_compressed.jpg"
            mac_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                ["sips", "-s", "format", "jpeg", str(mac_tmp_bmp), "--out", str(mac_similar)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # Create a visually distinct checkerboard image on the Mac
            mac_different = mac_dir / "checker.bmp"
            _make_bmp(mac_different, 64, 64, "checker")

            # Exact mode should find 0 matches
            exact_only = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                dry_run=True,
                visual_mode=False,
            )
            self.assertEqual(exact_only.exact_matches_found, 0)

            # Visual mode should match sunset_compressed.jpg and NOT checker.bmp
            visual_summary = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                dry_run=False,
                visual_mode=True,
                visual_threshold=6,
                cache_path=root / "visual_cache.sqlite",
            )
            self.assertEqual(visual_summary.exact_matches_found, 0)
            self.assertEqual(visual_summary.visual_matches_found, 1)
            self.assertEqual(visual_summary.files_moved, 1)
            self.assertFalse(mac_similar.exists())
            self.assertTrue((dups_dir / "sunset_compressed.jpg").exists())
            self.assertTrue(mac_different.exists())

            # Verify BK-tree & cache sanity
            h1 = compute_dhash(ext_img)
            h2 = compute_dhash(dups_dir / "sunset_compressed.jpg")
            h3 = compute_dhash(mac_different)
            self.assertLessEqual(hamming_distance(h1, h2), 6)
            self.assertGreater(hamming_distance(h1, h3), 10)

            tree: BKTree[str] = BKTree()
            tree.add(h1, "ext")
            tree.add(h3, "checker")
            hits = tree.search(h2, 6)
            self.assertEqual([item for _, item in hits], ["ext"])

            with HashCache(root / "visual_cache.sqlite") as cache:
                st = ext_img.stat()
                self.assertEqual(cache.get_dhash(ext_img, st.st_size, st.st_mtime_ns), h1)

    def test_apple_photos_library_safe_copy_and_album(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "External"
            mac_dir = root / "MacPictures"
            dups_dir = root / "Duplicates"
            lib_dir = mac_dir / "Photos Library.photoslibrary"
            ext_dir.mkdir()
            mac_dir.mkdir()

            match_bytes = b"\xff\xd8\xff\xe0" + b"APPLE_PHOTOS_MATCH" * 2000
            unique_bytes = b"\xff\xd8\xff\xe0" + b"APPLE_PHOTOS_UNIQUE" * 2000
            trashed_bytes = match_bytes  # Same bytes as external, but trashed in Photos!

            (ext_dir / "IMG_VACATION.JPG").write_bytes(match_bytes)
            uuids = _create_mock_photos_library(
                lib_dir,
                matching_bytes=match_bytes,
                unique_bytes=unique_bytes,
                trashed_bytes=trashed_bytes,
            )

            # Verify scanning the library directly skips trashed and counts cloud-only
            scan_res = scan_photos_library(lib_dir)
            self.assertTrue(scan_res.used_database)
            self.assertEqual(len(scan_res.images), 2)
            self.assertEqual(scan_res.cloud_only_skipped, 1)

            # Execute deduplication with mocked Photos.app AppleScript call
            with patch(
                "dup_img.deduplicator.add_photos_to_album",
                return_value=AlbumUpdateResult(
                    album_name="Duplicates on External Drive",
                    requested=1,
                    added=1,
                ),
            ) as mock_album:
                summary = run_deduplication(
                    external_dirs=[ext_dir],
                    mac_dirs=[mac_dir],  # Also verifies .photoslibrary is skipped by regular folder scan!
                    photos_library=lib_dir,
                    duplicates_dir=dups_dir,
                    dry_run=False,
                )

            # Regular scan should NOT double-count files inside .photoslibrary
            self.assertEqual(summary.mac_folder_images_scanned, 0)
            self.assertEqual(summary.photos_library_images_scanned, 2)
            self.assertEqual(summary.photos_library_cloud_only_skipped, 1)
            self.assertEqual(summary.exact_matches_found, 1)
            self.assertEqual(summary.photos_copied_to_duplicates, 1)
            self.assertEqual(summary.photos_added_to_album, 1)

            # CRITICAL: Original file inside .photoslibrary MUST still exist untouched!
            orig_in_lib = lib_dir / "originals" / "1" / f"{uuids['match']}.jpg"
            self.assertTrue(orig_in_lib.exists())

            # Exported copy must exist in Duplicates/Photos_Library_Duplicates/
            copied = dups_dir / "Photos_Library_Duplicates" / "IMG_VACATION_11111111.JPG"
            self.assertTrue(copied.exists())
            self.assertEqual(copied.read_bytes(), match_bytes)

            mock_album.assert_called_once_with(
                [uuids["match"]],
                album_name="Duplicates on External Drive",
            )

    def test_photos_fallback_without_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib_dir = Path(tmp) / "Legacy.photoslibrary"
            uuid_str = "11111111-2222-3333-4444-555555555555"
            img_path = lib_dir / "originals" / "1" / f"{uuid_str}.heic"
            img_path.parent.mkdir(parents=True)
            img_path.write_bytes(b"HEIC_BYTES" * 100)

            res = scan_photos_library(lib_dir)
            self.assertFalse(res.used_database)
            self.assertEqual(len(res.images), 1)
            self.assertEqual(res.images[0].photos_uuid, uuid_str)

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "Ext"
            mac_dir = root / "Mac"
            dups_dir = root / "Dups"
            ext_dir.mkdir()
            mac_dir.mkdir()

            content = b"CLI_IMAGE_DATA" * 1000
            (ext_dir / "a.jpg").write_bytes(content)
            (mac_dir / "a_copy.jpg").write_bytes(content)

            rc = cli.main(
                [
                    "--external",
                    str(ext_dir),
                    "--mac-dir",
                    str(mac_dir),
                    "--duplicates-dir",
                    str(dups_dir),
                    "--no-cache",
                    "--quiet",
                    "--execute",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse((mac_dir / "a_copy.jpg").exists())
            self.assertTrue((dups_dir / "a_copy.jpg").exists())

            manifests = list(dups_dir.glob("manifest_*.json"))
            self.assertEqual(len(manifests), 1)

            rc_undo = cli.main(["--undo", str(manifests[0]), "--execute"])
            self.assertEqual(rc_undo, 0)
            self.assertTrue((mac_dir / "a_copy.jpg").exists())

    def test_exact_video_dedup_and_media_type_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "Ext"
            mac_dir = root / "Mac"
            dups_dir = root / "Dups"
            ext_dir.mkdir()
            mac_dir.mkdir()

            img_bytes = b"\xff\xd8\xff\xe0" + b"IMG_PAYLOAD" * 1000
            vid_bytes = b"\x00\x00\x00\x18ftypmp42" + b"VID_PAYLOAD" * 5000
            mac_only_vid = b"\x00\x00\x00\x18ftypqt  " + b"MAC_ONLY_VID" * 3000

            (ext_dir / "photo.jpg").write_bytes(img_bytes)
            (ext_dir / "clip.mp4").write_bytes(vid_bytes)

            (mac_dir / "photo_copy.jpg").write_bytes(img_bytes)
            (mac_dir / "clips" / "clip_copy.mov").parent.mkdir(parents=True)
            (mac_dir / "clips" / "clip_copy.mov").write_bytes(vid_bytes)
            (mac_dir / "mac_only.mov").write_bytes(mac_only_vid)

            # media_filter="images" should only see the photo
            img_only = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                media_filter="images",
                dry_run=True,
            )
            self.assertEqual(img_only.external_images_scanned, 1)
            self.assertEqual(img_only.external_videos_scanned, 0)
            self.assertEqual(img_only.exact_matches_found, 1)
            self.assertEqual(img_only.records[0].media_kind, "image")

            # media_filter="videos" should only see the videos and move only clip_copy.mov
            vid_only = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                media_filter="videos",
                dry_run=False,
            )
            self.assertEqual(vid_only.external_images_scanned, 0)
            self.assertEqual(vid_only.external_videos_scanned, 1)
            self.assertEqual(vid_only.mac_folder_videos_scanned, 2)
            self.assertEqual(vid_only.exact_matches_found, 1)
            self.assertEqual(vid_only.files_moved, 1)
            self.assertEqual(vid_only.records[0].media_kind, "video")
            self.assertFalse((mac_dir / "clips" / "clip_copy.mov").exists())
            self.assertTrue((dups_dir / "clips" / "clip_copy.mov").exists())
            self.assertTrue((mac_dir / "photo_copy.jpg").exists())
            self.assertTrue((mac_dir / "mac_only.mov").exists())

            # Undo restores the moved video cleanly
            manifest = write_manifest_json(vid_only, dups_dir / "manifest.json")
            undo_res = undo_from_manifest(manifest, dry_run=False)
            self.assertEqual(undo_res["restored"], 1)
            self.assertTrue((mac_dir / "clips" / "clip_copy.mov").exists())

    def test_apple_photos_videos_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "Ext"
            lib_dir = root / "Photos Library.photoslibrary"
            dups_dir = root / "Dups"
            ext_dir.mkdir()

            photo_bytes = b"\xff\xd8\xff\xe0" + b"PHOTOS_IMG" * 1000
            video_bytes = b"\x00\x00\x00\x18ftypqt  " + b"PHOTOS_VID" * 3000
            (ext_dir / "vacation.jpg").write_bytes(photo_bytes)
            (ext_dir / "vacation.mov").write_bytes(video_bytes)

            photo_uuid = "11111111-1111-1111-1111-111111111111"
            video_uuid = "22222222-2222-2222-2222-222222222222"
            (lib_dir / "originals" / "1").mkdir(parents=True)
            (lib_dir / "originals" / "2").mkdir(parents=True)
            (lib_dir / "originals" / "1" / f"{photo_uuid}.jpg").write_bytes(photo_bytes)
            (lib_dir / "originals" / "2" / f"{video_uuid}.mov").write_bytes(video_bytes)

            db_path = lib_dir / "database" / "Photos.sqlite"
            db_path.parent.mkdir(parents=True)
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE ZASSET (
                    Z_PK INTEGER PRIMARY KEY,
                    ZUUID TEXT,
                    ZDIRECTORY TEXT,
                    ZFILENAME TEXT,
                    ZTRASHEDSTATE INTEGER,
                    ZKIND INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE ZADDITIONALASSETATTRIBUTES (
                    Z_PK INTEGER PRIMARY KEY,
                    ZASSET INTEGER,
                    ZORIGINALFILENAME TEXT
                )
                """
            )
            conn.execute(
                "INSERT INTO ZASSET VALUES (1, ?, '1', ?, 0, 0)",
                (photo_uuid, f"{photo_uuid}.jpg"),
            )
            conn.execute(
                "INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (1, 1, 'IMG_0001.JPG')"
            )
            conn.execute(
                "INSERT INTO ZASSET VALUES (2, ?, '2', ?, 0, 1)",
                (video_uuid, f"{video_uuid}.mov"),
            )
            conn.execute(
                "INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (2, 2, 'MOV_0002.MOV')"
            )
            conn.commit()
            conn.close()

            with patch(
                "dup_img.deduplicator.add_photos_to_album",
                return_value=AlbumUpdateResult(
                    album_name="Duplicates on External Drive",
                    requested=2,
                    added=2,
                ),
            ) as mock_album:
                summary = run_deduplication(
                    external_dirs=[ext_dir],
                    mac_dirs=[],
                    photos_library=lib_dir,
                    duplicates_dir=dups_dir,
                    media_filter="all",
                    dry_run=False,
                )

            self.assertEqual(summary.photos_library_images_scanned, 1)
            self.assertEqual(summary.photos_library_videos_scanned, 1)
            self.assertEqual(summary.exact_matches_found, 2)
            self.assertEqual(summary.photos_copied_to_duplicates, 2)
            self.assertTrue((lib_dir / "originals" / "2" / f"{video_uuid}.mov").exists())
            self.assertTrue((dups_dir / "Photos_Library_Duplicates" / "MOV_0002_22222222.MOV").exists())
            called_uuids = mock_album.call_args.args[0]
            self.assertEqual(set(called_uuids), {photo_uuid, video_uuid})

    def test_video_fingerprint_distance_and_serialization(self) -> None:
        fp1 = VideoFingerprint(duration_sec=10.0, frame_hashes=(0x1111, 0x2222, 0x3333))
        fp2 = VideoFingerprint.deserialize(fp1.serialize())
        self.assertEqual(fp1, fp2)
        self.assertEqual(video_fingerprint_distance(fp1, fp2), 0)

        # Incompatible durations must return None even with identical frames
        fp_long = VideoFingerprint(duration_sec=30.0, frame_hashes=(0x1111, 0x2222, 0x3333))
        self.assertIsNone(video_fingerprint_distance(fp1, fp_long))

        # Test pure-Python MP4/MOV moov/mvhd duration header parser (v0 + v1)
        with tempfile.TemporaryDirectory() as tmp:
            ftyp = struct.pack(">I4s4sI", 16, b"ftyp", b"mp42", 0)
            mdat = struct.pack(">I4s", 1008, b"mdat") + (b"\x00" * 1000)

            # mvhd version 0: timescale=1000, duration=15500 -> 15.5s
            mvhd_v0_body = b"\x00\x00\x00\x00" + struct.pack(">IIII", 0, 0, 1000, 15500) + (b"\x00" * 80)
            mvhd_v0 = struct.pack(">I4s", 8 + len(mvhd_v0_body), b"mvhd") + mvhd_v0_body
            moov_v0 = struct.pack(">I4s", 8 + len(mvhd_v0), b"moov") + mvhd_v0
            p0 = Path(tmp) / "clip_v0.mov"
            p0.write_bytes(ftyp + mdat + moov_v0)
            self.assertAlmostEqual(probe_mp4_duration(p0) or 0.0, 15.5, places=3)

            # mvhd version 1 (64-bit): timescale=600, duration=36000 -> 60.0s
            mvhd_v1_body = b"\x01\x00\x00\x00" + struct.pack(">QQIQ", 0, 0, 600, 36000) + (b"\x00" * 80)
            mvhd_v1 = struct.pack(">I4s", 8 + len(mvhd_v1_body), b"mvhd") + mvhd_v1_body
            moov_v1 = struct.pack(">I4s", 8 + len(mvhd_v1), b"moov") + mvhd_v1
            p1 = Path(tmp) / "clip_v1.mp4"
            p1.write_bytes(ftyp + mdat + moov_v1)
            self.assertAlmostEqual(probe_mp4_duration(p1) or 0.0, 60.0, places=3)

    @unittest.skipUnless(HAS_CLANG, "Requires macOS clang/AVFoundation")
    def test_avfoundation_video_helper_compiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            helper_bin = _ensure_avfoundation_helper(cache_dir=Path(tmp))
            self.assertTrue(helper_bin.exists())
            self.assertTrue(os.access(helper_bin, os.X_OK))
            # Invoking with no args should exit cleanly with usage code 2
            proc = subprocess.run([str(helper_bin)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("Usage: video_dhash", proc.stderr)

    def test_visual_video_matching_pipeline_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "Ext"
            mac_dir = root / "Mac"
            dups_dir = root / "Dups"
            ext_dir.mkdir()
            mac_dir.mkdir()

            ext_vid = (ext_dir / "holiday.mov").resolve()
            mac_reencoded = (mac_dir / "holiday_compressed.mp4").resolve()
            mac_different = (mac_dir / "other_scene.mov").resolve()
            mac_longer = (mac_dir / "holiday_extended.mov").resolve()

            # Distinct byte sizes & contents so exact SHA-256 will NOT match
            ext_vid.write_bytes(b"\x00\x00\x00\x18ftypqt  " + b"A" * 4000)
            mac_reencoded.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"B" * 2500)
            mac_different.write_bytes(b"\x00\x00\x00\x18ftypqt  " + b"C" * 3100)
            mac_longer.write_bytes(b"\x00\x00\x00\x18ftypqt  " + b"D" * 6200)

            fp_map = {
                ext_vid: VideoFingerprint(
                    duration_sec=15.0,
                    frame_hashes=(0x0F0F0F0F0F0F0F0F, 0x123456789ABCDEF0, 0xF0F0F0F0F0F0F0F0),
                ),
                # 2-bit difference per frame, same duration -> should MATCH visually
                mac_reencoded: VideoFingerprint(
                    duration_sec=15.2,
                    frame_hashes=(0x0F0F0F0F0F0F0F0C, 0x123456789ABCDEF3, 0xF0F0F0F0F0F0F0F3),
                ),
                # Completely different frames, same duration -> should NOT match
                mac_different: VideoFingerprint(
                    duration_sec=15.0,
                    frame_hashes=(0xFFFFFFFFFFFFFFFF, 0xEDCBA9876543210F, 0x0000000000000000),
                ),
                # Same frames, incompatible duration (45s vs 15s) -> should NOT match
                mac_longer: VideoFingerprint(
                    duration_sec=45.0,
                    frame_hashes=(0x0F0F0F0F0F0F0F0F, 0x123456789ABCDEF0, 0xF0F0F0F0F0F0F0F0),
                ),
            }

            def _fake_fp(path: Path) -> VideoFingerprint:
                return fp_map[path.resolve()]

            # Exact mode finds 0 matches
            exact_res = run_deduplication(
                external_dirs=[ext_dir],
                mac_dirs=[mac_dir],
                duplicates_dir=dups_dir,
                media_filter="videos",
                visual_mode=False,
                dry_run=True,
            )
            self.assertEqual(exact_res.exact_matches_found, 0)

            # Visual mode matches ONLY mac_reencoded.mp4
            cache_db = root / "vid_cache.sqlite"
            with patch("dup_img.deduplicator.compute_video_fingerprint", side_effect=_fake_fp):
                visual_res = run_deduplication(
                    external_dirs=[ext_dir],
                    mac_dirs=[mac_dir],
                    duplicates_dir=dups_dir,
                    media_filter="videos",
                    visual_mode=True,
                    visual_threshold=6,
                    dry_run=False,
                    cache_path=cache_db,
                )

            self.assertEqual(visual_res.errors, [])
            self.assertEqual(visual_res.visual_matches_found, 1)
            self.assertEqual(visual_res.files_moved, 1)
            self.assertEqual(visual_res.records[0].media_kind, "video")
            self.assertEqual(visual_res.records[0].hamming_distance, 2)
            self.assertFalse(mac_reencoded.exists())
            self.assertTrue((dups_dir / "holiday_compressed.mp4").exists())
            self.assertTrue(mac_different.exists())
            self.assertTrue(mac_longer.exists())

            # Verify HashCache persisted and reloads the serialized fingerprint
            with HashCache(cache_db) as cache:
                st = ext_vid.stat()
                cached_str = cache.get_video_fp(ext_vid, st.st_size, st.st_mtime_ns)
                self.assertEqual(cached_str, fp_map[ext_vid].serialize())

    def test_within_drive_exact_dedup_keep_strategies_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ssd = Path(tmp) / "PhotosSSD"
            dups_dir = ssd / "Duplicates"
            (ssd / "2022").mkdir(parents=True)
            (ssd / "backup" / "2022").mkdir(parents=True)

            photo_payload = b"\xff\xd8\xff\xe0" + b"SSD_PHOTO_DUP" * 1000
            video_payload = b"\x00\x00\x00\x18ftypmp42" + b"SSD_VIDEO_DUP" * 3000
            unique_payload = b"\xff\xd8\xff\xe0" + b"SSD_UNIQUE" * 800

            # 3 copies of the same photo with distinct mtimes & depths
            p_orig = ssd / "2022" / "trip.jpg"
            p_copy1 = ssd / "backup" / "2022" / "trip_copy.jpg"
            p_copy2 = ssd / "2022" / "trip (1).jpg"
            p_orig.write_bytes(photo_payload)
            p_copy1.write_bytes(photo_payload)
            p_copy2.write_bytes(photo_payload)
            os.utime(p_orig, (1_700_000_000, 1_700_000_000))   # oldest
            os.utime(p_copy1, (1_700_001_000, 1_700_001_000))  # middle
            os.utime(p_copy2, (1_700_002_000, 1_700_002_000))  # newest

            # 2 copies of the same video
            v_orig = ssd / "2022" / "clip.mp4"
            v_dup = ssd / "backup" / "2022" / "clip.mp4"
            v_orig.write_bytes(video_payload)
            v_dup.write_bytes(video_payload)
            os.utime(v_orig, (1_700_000_000, 1_700_000_000))
            os.utime(v_dup, (1_700_001_000, 1_700_001_000))

            # 1 unique file
            p_unique = ssd / "2022" / "unique.jpg"
            p_unique.write_bytes(unique_payload)

            # Dry run with keep="newest" should keep p_copy2
            dry_newest = run_within_deduplication(
                target_dirs=[ssd],
                duplicates_dir=dups_dir,
                keep_strategy="newest",
                dry_run=True,
            )
            self.assertEqual(dry_newest.exact_matches_found, 3)  # 2 extra photos + 1 extra video
            kept_paths = {Path(r.external_match_path).name for r in dry_newest.records}
            self.assertIn("trip (1).jpg", kept_paths)

            # Execute via CLI with default keep="oldest" (defaults duplicates_dir to ssd/Duplicates)
            rc = cli.main(["--within", str(ssd), "--no-cache", "--quiet", "--execute"])
            self.assertEqual(rc, 0)

            # Oldest copies + unique file stay in place
            self.assertTrue(p_orig.exists())
            self.assertTrue(v_orig.exists())
            self.assertTrue(p_unique.exists())

            # Extra copies moved into ssd/Duplicates preserving relative layout
            self.assertFalse(p_copy1.exists())
            self.assertFalse(p_copy2.exists())
            self.assertFalse(v_dup.exists())
            self.assertTrue((dups_dir / "backup" / "2022" / "trip_copy.jpg").exists())
            self.assertTrue((dups_dir / "2022" / "trip (1).jpg").exists())
            self.assertTrue((dups_dir / "backup" / "2022" / "clip.mp4").exists())

            # Re-scanning ssd excludes ssd/Duplicates -> 0 duplicates remaining
            rescan = run_within_deduplication(
                target_dirs=[ssd],
                duplicates_dir=dups_dir,
                dry_run=True,
            )
            self.assertEqual(rescan.exact_matches_found, 0)

            # Undo restores all 3 moved files cleanly
            manifests = list(dups_dir.glob("manifest_*.json"))
            self.assertEqual(len(manifests), 1)
            rc_undo = cli.main(["--undo", str(manifests[0]), "--execute"])
            self.assertEqual(rc_undo, 0)
            self.assertTrue(p_copy1.exists())
            self.assertTrue(p_copy2.exists())
            self.assertTrue(v_dup.exists())

            # Combining --within with --external must fail with exit code 2
            rc_bad = cli.main(["--within", str(ssd), "--external", str(ssd)])
            self.assertEqual(rc_bad, 2)

    def test_within_drive_visual_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ssd = Path(tmp) / "PhotosSSD"
            dups_dir = ssd / "Duplicates"
            ssd.mkdir()

            orig_bmp = ssd / "sunset.bmp"
            _make_bmp(orig_bmp, 64, 64, "gradient_h")
            os.utime(orig_bmp, (1_700_000_000, 1_700_000_000))

            # Resized/compressed JPEG copy of sunset.bmp
            tmp_small = Path(tmp) / "small.bmp"
            _make_bmp(tmp_small, 48, 48, "gradient_h")
            dup_jpg = ssd / "sunset_small.jpg"
            proc = subprocess.run(
                ["sips", "-s", "format", "jpeg", str(tmp_small), "--out", str(dup_jpg)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            os.utime(dup_jpg, (1_700_001_000, 1_700_001_000))

            # Distinct image
            other_bmp = ssd / "checker.bmp"
            _make_bmp(other_bmp, 64, 64, "checker")

            summary = run_within_deduplication(
                target_dirs=[ssd],
                duplicates_dir=dups_dir,
                visual_mode=True,
                visual_threshold=6,
                dry_run=False,
            )
            self.assertEqual(summary.exact_matches_found, 0)
            self.assertEqual(summary.visual_matches_found, 1)
            self.assertEqual(summary.files_moved, 1)
            self.assertTrue(orig_bmp.exists())
            self.assertTrue(other_bmp.exists())
            self.assertFalse(dup_jpg.exists())
            self.assertTrue((dups_dir / "sunset_small.jpg").exists())

    def test_within_apple_photos_keeps_one_and_tags_only_extra_copies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib_dir = root / "Photos Library.photoslibrary"
            dups_dir = root / "Duplicates"

            dup_bytes = b"\xff\xd8\xff\xe0" + b"INTERNAL_APPLE_PHOTOS_DUP" * 1000
            unique_bytes = b"\xff\xd8\xff\xe0" + b"INTERNAL_APPLE_PHOTOS_UNIQUE" * 1000

            uuid_old = "11111111-1111-1111-1111-111111111111"
            uuid_new = "22222222-2222-2222-2222-222222222222"
            uuid_uniq = "33333333-3333-3333-3333-333333333333"

            (lib_dir / "originals" / "1").mkdir(parents=True)
            (lib_dir / "originals" / "2").mkdir(parents=True)
            (lib_dir / "originals" / "3").mkdir(parents=True)

            p_old = lib_dir / "originals" / "1" / f"{uuid_old}.jpg"
            p_new = lib_dir / "originals" / "2" / f"{uuid_new}.jpg"
            p_uniq = lib_dir / "originals" / "3" / f"{uuid_uniq}.jpg"
            p_old.write_bytes(dup_bytes)
            p_new.write_bytes(dup_bytes)
            p_uniq.write_bytes(unique_bytes)
            os.utime(p_old, (1_700_000_000, 1_700_000_000))
            os.utime(p_new, (1_700_005_000, 1_700_005_000))

            db_path = lib_dir / "database" / "Photos.sqlite"
            db_path.parent.mkdir(parents=True)
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE ZASSET (
                    Z_PK INTEGER PRIMARY KEY,
                    ZUUID TEXT,
                    ZDIRECTORY TEXT,
                    ZFILENAME TEXT,
                    ZTRASHEDSTATE INTEGER,
                    ZKIND INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE ZADDITIONALASSETATTRIBUTES (
                    Z_PK INTEGER PRIMARY KEY,
                    ZASSET INTEGER,
                    ZORIGINALFILENAME TEXT
                )
                """
            )
            for pk, u, d, orig in (
                (1, uuid_old, "1", "IMG_ORIG.JPG"),
                (2, uuid_new, "2", "IMG_COPY.JPG"),
                (3, uuid_uniq, "3", "IMG_UNIQ.JPG"),
            ):
                conn.execute("INSERT INTO ZASSET VALUES (?, ?, ?, ?, 0, 0)", (pk, u, d, f"{u}.jpg"))
                conn.execute("INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES (?, ?, ?)", (pk, pk, orig))
            conn.commit()
            conn.close()

            with patch(
                "dup_img.deduplicator.add_photos_to_album",
                return_value=AlbumUpdateResult(
                    album_name="Duplicates in Apple Photos",
                    requested=1,
                    added=1,
                ),
            ) as mock_album:
                rc = cli.main(
                    [
                        "--within-photos",
                        "--photos-library",
                        str(lib_dir),
                        "--duplicates-dir",
                        str(dups_dir),
                        "--no-cache",
                        "--quiet",
                        "--execute",
                    ]
                )

            self.assertEqual(rc, 0)
            # Both originals inside .photoslibrary remain untouched
            self.assertTrue(p_old.exists())
            self.assertTrue(p_new.exists())
            # ONLY the newer extra duplicate (uuid_new) is copied & added to the album!
            self.assertTrue((dups_dir / "Photos_Library_Duplicates" / "IMG_COPY_22222222.JPG").exists())
            self.assertFalse((dups_dir / "Photos_Library_Duplicates" / "IMG_ORIG_11111111.JPG").exists())
            mock_album.assert_called_once_with(
                [uuid_new],
                album_name="Duplicates in Apple Photos",
            )


if __name__ == "__main__":
    unittest.main()
