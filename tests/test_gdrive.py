"""Automated tests for Google Drive duplicate finder (dup_img.gdrive)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from dup_img import gdrive


class _MockRequest:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def execute(self) -> Any:
        return self._payload


class _MockFilesResource:
    """In-memory mock of Google Drive v3 `service.files()`."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items: dict[str, dict[str, Any]] = {dict_item["id"]: dict(dict_item) for dict_item in items}
        self._next_id = 1000
        self.update_calls: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []

    def list(self, *, q: str = "", pageToken: str | None = None, **_: Any) -> _MockRequest:
        is_folder_query = f"mimeType = '{gdrive.FOLDER_MIME}'" in q
        is_non_folder_query = f"mimeType != '{gdrive.FOLDER_MIME}'" in q
        matched: list[dict[str, Any]] = []

        for item in self.items.values():
            if item.get("trashed"):
                continue
            mime = item.get("mimeType", "")
            if is_folder_query and mime != gdrive.FOLDER_MIME:
                continue
            if is_non_folder_query and mime == gdrive.FOLDER_MIME:
                continue
            if "name = '" in q:
                # Extract quoted folder name for duplicate-folder lookup
                start = q.index("name = '") + len("name = '")
                end = q.index("'", start)
                wanted_name = q[start:end]
                if item.get("name") != wanted_name:
                    continue
            if " in parents" in q:
                # Extract '<parent>' in parents
                idx = q.index(" in parents")
                before = q[:idx]
                parent_id = before.rsplit("'", 2)[1]
                parents = item.get("parents", [])
                if parent_id == "root":
                    if "root" not in parents:
                        continue
                elif parent_id not in parents:
                    continue
            matched.append(dict(item))

        return _MockRequest({"files": matched})

    def get(self, *, fileId: str, **_: Any) -> _MockRequest:
        if fileId not in self.items:
            raise KeyError(f"Missing fileId: {fileId}")
        return _MockRequest(dict(self.items[fileId]))

    def create(self, *, body: dict[str, Any], **_: Any) -> _MockRequest:
        self._next_id += 1
        new_id = f"folder_{self._next_id}"
        record = {
            "id": new_id,
            "name": body["name"],
            "mimeType": body["mimeType"],
            "parents": list(body.get("parents", ["root"])),
            "trashed": False,
        }
        self.items[new_id] = record
        self.create_calls.append(dict(record))
        return _MockRequest({"id": new_id, "name": record["name"]})

    def update(
        self,
        *,
        fileId: str,
        addParents: str = "",
        removeParents: str = "",
        **_: Any,
    ) -> _MockRequest:
        item = self.items[fileId]
        parents = list(item.get("parents", []))
        if removeParents:
            for rem in removeParents.split(","):
                if rem in parents:
                    parents.remove(rem)
        if addParents:
            for add in addParents.split(","):
                if add and add not in parents:
                    parents.append(add)
        item["parents"] = parents
        self.update_calls.append(
            {
                "fileId": fileId,
                "addParents": addParents,
                "removeParents": removeParents,
                "new_parents": list(parents),
            }
        )
        return _MockRequest({"id": fileId, "parents": parents})


class _MockDriveService:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._files = _MockFilesResource(items)

    def files(self) -> _MockFilesResource:
        return self._files


def _sample_drive_items() -> list[dict[str, Any]]:
    return [
        # Folders
        {"id": "f_photos", "name": "Photos", "mimeType": gdrive.FOLDER_MIME, "parents": ["root"]},
        {"id": "f_backup", "name": "Backup", "mimeType": gdrive.FOLDER_MIME, "parents": ["f_photos"]},
        {"id": "f_docs", "name": "Docs", "mimeType": gdrive.FOLDER_MIME, "parents": ["root"]},
        # Duplicate photo (2 copies, same MD5 + size)
        {
            "id": "img_1",
            "name": "beach.jpg",
            "mimeType": "image/jpeg",
            "size": "500000",
            "md5Checksum": "aaa111",
            "parents": ["f_photos"],
            "createdTime": "2023-01-10T10:00:00Z",
            "modifiedTime": "2023-01-10T10:00:00Z",
            "webViewLink": "https://drive.google.com/file/d/img_1/view",
        },
        {
            "id": "img_2",
            "name": "beach_copy.jpg",
            "mimeType": "image/jpeg",
            "size": "500000",
            "md5Checksum": "aaa111",
            "parents": ["f_backup"],
            "createdTime": "2024-05-01T10:00:00Z",
            "modifiedTime": "2024-05-01T10:00:00Z",
            "webViewLink": "https://drive.google.com/file/d/img_2/view",
        },
        # Duplicate video (2 copies)
        {
            "id": "vid_1",
            "name": "clip.mp4",
            "mimeType": "video/mp4",
            "size": "12000000",
            "md5Checksum": "bbb222",
            "parents": ["f_photos"],
            "createdTime": "2023-02-01T10:00:00Z",
            "modifiedTime": "2023-02-01T10:00:00Z",
        },
        {
            "id": "vid_2",
            "name": "clip_backup.mp4",
            "mimeType": "video/mp4",
            "size": "12000000",
            "md5Checksum": "bbb222",
            "parents": ["f_backup"],
            "createdTime": "2024-02-01T10:00:00Z",
            "modifiedTime": "2024-02-01T10:00:00Z",
        },
        # Duplicate PDF (in Docs folder)
        {
            "id": "pdf_1",
            "name": "receipt.pdf",
            "mimeType": "application/pdf",
            "size": "40000",
            "md5Checksum": "ccc333",
            "parents": ["f_docs"],
            "createdTime": "2022-06-01T10:00:00Z",
            "modifiedTime": "2022-06-01T10:00:00Z",
        },
        {
            "id": "pdf_2",
            "name": "receipt (1).pdf",
            "mimeType": "application/pdf",
            "size": "40000",
            "md5Checksum": "ccc333",
            "parents": ["f_docs"],
            "createdTime": "2023-06-01T10:00:00Z",
            "modifiedTime": "2023-06-01T10:00:00Z",
        },
        # Unique image
        {
            "id": "img_unique",
            "name": "unique.png",
            "mimeType": "image/png",
            "size": "200000",
            "md5Checksum": "ddd444",
            "parents": ["f_photos"],
            "createdTime": "2024-01-01T10:00:00Z",
            "modifiedTime": "2024-01-01T10:00:00Z",
        },
        # Native Google Doc (no md5Checksum) -> must be ignored cleanly
        {
            "id": "gdoc_1",
            "name": "Notes",
            "mimeType": "application/vnd.google-apps.document",
            "parents": ["f_docs"],
        },
        # Trashed copy of beach.jpg -> must be ignored
        {
            "id": "img_trashed",
            "name": "beach_trashed.jpg",
            "mimeType": "image/jpeg",
            "size": "500000",
            "md5Checksum": "aaa111",
            "parents": ["f_photos"],
            "trashed": True,
        },
    ]


class GoogleDriveDedupTests(unittest.TestCase):
    def test_dry_run_execute_rescan_and_undo(self) -> None:
        service = _MockDriveService(_sample_drive_items())

        # 1. Dry-run finds all 3 exact duplicates (image + video + pdf) and creates/moves nothing
        dry = gdrive.run_gdrive_deduplication(service, dry_run=True)
        self.assertEqual(dry.files_scanned, 7)
        self.assertEqual(dry.duplicates_found, 3)
        self.assertEqual(dry.files_moved, 0)
        self.assertEqual(len(service.files().create_calls), 0)
        self.assertEqual(len(service.files().update_calls), 0)

        # 2. Execute creates Duplicates folder and moves newer copies into it
        exec_res = gdrive.run_gdrive_deduplication(service, dry_run=False)
        self.assertEqual(exec_res.duplicates_found, 3)
        self.assertEqual(exec_res.files_moved, 3)
        self.assertIsNotNone(exec_res.duplicates_folder_id)
        dup_folder_id = exec_res.duplicates_folder_id
        assert dup_folder_id is not None

        # Originals stayed in place; duplicates moved to Duplicates folder
        self.assertEqual(service.files().items["img_1"]["parents"], ["f_photos"])
        self.assertEqual(service.files().items["img_2"]["parents"], [dup_folder_id])
        self.assertEqual(service.files().items["vid_1"]["parents"], ["f_photos"])
        self.assertEqual(service.files().items["vid_2"]["parents"], [dup_folder_id])
        self.assertEqual(service.files().items["pdf_1"]["parents"], ["f_docs"])
        self.assertEqual(service.files().items["pdf_2"]["parents"], [dup_folder_id])

        # 3. Re-scan must skip Duplicates folder -> 0 duplicates remaining!
        rescan = gdrive.run_gdrive_deduplication(service, dry_run=True)
        self.assertEqual(rescan.duplicates_found, 0)

        # 4. Write manifest + CSV, then undo restores all 3 files to original parents!
        with tempfile.TemporaryDirectory() as tmp:
            manifest = gdrive.write_gdrive_manifest_json(exec_res, Path(tmp) / "m.json")
            csv_path = gdrive.write_gdrive_report_csv(exec_res, Path(tmp) / "r.csv")
            self.assertTrue(manifest.exists())
            self.assertTrue(csv_path.exists())

            undo_dry = gdrive.undo_gdrive_manifest(service, manifest, dry_run=True)
            self.assertEqual(undo_dry["restored"], 3)
            self.assertEqual(service.files().items["img_2"]["parents"], [dup_folder_id])

            undo_exec = gdrive.undo_gdrive_manifest(service, manifest, dry_run=False)
            self.assertEqual(undo_exec["restored"], 3)
            self.assertEqual(undo_exec["errors"], [])
            self.assertEqual(service.files().items["img_2"]["parents"], ["f_backup"])
            self.assertEqual(service.files().items["vid_2"]["parents"], ["f_backup"])
            self.assertEqual(service.files().items["pdf_2"]["parents"], ["f_docs"])

    def test_media_filter_scope_and_keep_newest(self) -> None:
        service = _MockDriveService(_sample_drive_items())

        # Scope to Photos folder + media_filter="images" + keep="newest"
        res = gdrive.run_gdrive_deduplication(
            service,
            scope_folder_name="Photos",
            media_filter="images",
            keep_strategy="newest",
            dry_run=True,
        )
        self.assertEqual(res.scope_folder_id, "f_photos")
        self.assertEqual(res.files_scanned, 3)  # img_1, img_2, img_unique
        self.assertEqual(res.duplicates_found, 1)
        # keep="newest" keeps img_2 (2024) and plans to move img_1 (2023)
        self.assertEqual(res.records[0].kept_file_id, "img_2")
        self.assertEqual(res.records[0].file_id, "img_1")

    def test_cli_end_to_end_with_mock_service(self) -> None:
        service = _MockDriveService(_sample_drive_items())
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "gdrive_manifest.json"
            with patch("dup_img.gdrive.build_drive_service", return_value=service):
                rc = gdrive.main(
                    [
                        "--media-type",
                        "media",
                        "--report-json",
                        str(manifest),
                        "--quiet",
                        "--execute",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(manifest.exists())
            # Media filter moved image + video duplicates (2), left PDFs untouched
            self.assertEqual(service.files().items["pdf_2"]["parents"], ["f_docs"])
            self.assertNotEqual(service.files().items["img_2"]["parents"], ["f_backup"])
            self.assertNotEqual(service.files().items["vid_2"]["parents"], ["f_backup"])


if __name__ == "__main__":
    unittest.main()
