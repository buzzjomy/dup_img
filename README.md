# dup_img — macOS Duplicate Image & Video Finder

Find **images and videos** on your Mac (**regular folders** and/or your **Apple Photos library**) that already exist on a connected **external hard drive**, and safely move the Mac duplicates into a `Duplicates` folder on your Mac.

## Key Features

- **Images + Videos (`--media-type`)**: Scans both photos (`.jpg`, `.heic`, `.png`, RAW, etc.) and videos (`.mov`, `.mp4`, `.m4v`, `.mkv`, `.avi`, `.webm`, `.mts`, etc.) by default (`--media-type all`), or filter with `--media-type images` / `--media-type videos`.
- **Cross-drive only**: Only flags Mac files that already exist on the external hard drive (extra duplicates solely on your Mac are left alone; external drive files are never modified).
- **Safe by default (Dry-Run)**: Previews all detected duplicates without moving anything until you pass `--execute`.
- **Reversible moves (`--undo`)**: Every `--execute` run saves a JSON manifest so you can restore moved files back to their exact original paths.
- **Fast exact matching (default)**: Pre-filters by file size, then partial hash (first + last 64 KB), then verifies full **SHA-256** — huge speedup for multi-gigabyte videos over USB!
- **Optional visual/perceptual matching (`--visual`)**:
  - **Images**: 64-bit difference hash (**dHash**) + BK-tree (catches resized, re-compressed, or HEIC vs. JPEG copies).
  - **Videos**: 3-frame perceptual **dHash** sampled at 20%, 50%, and 80% of video duration + duration compatibility check (catches re-encoded `.mov` vs. `.mp4`, H.264 vs. HEVC, or compressed copies). Uses macOS hardware-accelerated **AVFoundation** out of the box (plus `ffmpeg` automatically if installed for `.mkv`/`.avi`/`.webm`).
- **Safe Apple Photos support (`--include-photos`)**: Never moves or deletes files inside `Photos Library.photoslibrary` (which would corrupt Apple's SQLite database). Reads a temporary snapshot of `Photos.sqlite` (both photos `ZKIND=0` and videos `ZKIND=1`), copies matched originals into `<duplicates-dir>/Photos_Library_Duplicates/`, and adds them to an album (`Duplicates on External Drive`) in **Photos.app** so you can review and remove them safely inside Photos.
- **Multithreaded & cached**: Uses `ThreadPoolExecutor` (`--workers`, default `4`) with a persistent SQLite hash cache.

## Quick Start

### 1. Find your external hard drive path

```bash
python3 find_duplicates.py --list-volumes
```

### 2. Preview duplicates (Dry-Run — moves nothing)

Scan both images and videos across `~/Pictures`, `~/Movies`, and your Apple Photos library:

```bash
python3 find_duplicates.py \
  --external "/Volumes/MyDrive" \
  --mac-dir ~/Pictures \
  --mac-dir ~/Movies \
  --include-photos \
  --duplicates-dir ~/Pictures/Duplicates
```

To scan **videos only** (exact + visual re-encoded duplicates):

```bash
python3 find_duplicates.py \
  --external "/Volumes/MyDrive" \
  --mac-dir ~/Movies \
  --include-photos \
  --media-type videos \
  --visual \
  --report-csv video_duplicates.csv
```

### 3. Move duplicates into the Mac `Duplicates` folder

Once the dry-run summary looks right, add `--execute`:

```bash
python3 find_duplicates.py \
  --external "/Volumes/MyDrive" \
  --mac-dir ~/Pictures \
  --mac-dir ~/Movies \
  --include-photos \
  --duplicates-dir ~/Pictures/Duplicates \
  --execute
```

- **Regular Mac folder duplicates** (images & videos) are moved into `~/Pictures/Duplicates` (preserving subfolder layout and avoiding filename collisions with `_dup1`, `_dup2`, …).
- **Apple Photos library duplicates** (photos & videos) are copied into `~/Pictures/Duplicates/Photos_Library_Duplicates/` and added to the **`Duplicates on External Drive`** album in Photos.app. To safely remove them from Apple Photos after reviewing:
  1. Open **Photos.app** → **Albums** → **`Duplicates on External Drive`**.
  2. Press `Cmd+A` to select all, then `Cmd+Delete` to move them to Recently Deleted.

### 4. Find duplicates *within* a single drive, folder, or Apple Photos (`--within` / `--within-photos`)

To deduplicate directly inside an external SSD (keeping one copy in place and moving extra copies into `/Volumes/Photos/Duplicates`):

```bash
# Preview first (dry-run)
python3 find_duplicates.py --within "/Volumes/Photos" --report-csv ssd_duplicates.csv

# Execute moves (instant same-drive move into /Volumes/Photos/Duplicates)
python3 find_duplicates.py --within "/Volumes/Photos" --execute
```

To find duplicates **inside Apple Photos on your Mac itself** (keeps 1 original, copies extra copies into `~/Pictures/Duplicates/Photos_Library_Duplicates/`, and adds only the extra copies to the **`Duplicates in Apple Photos`** album in Photos.app):

```bash
# Preview first (exact match — add --visual to also catch resized/re-compressed copies)
python3 find_duplicates.py --within-photos --report-csv mac_photos_duplicates.csv

# Execute (copies extra duplicates and tags them in Photos.app)
python3 find_duplicates.py --within-photos --execute
```

Use `--keep oldest` (default, tie-breaks by shortest path), `--keep shortest-path`, or `--keep newest` to control which copy stays in place.

### 5. Find & move duplicates inside Google Drive (`find_gdrive_duplicates.py`)

Uses Google Drive's server-side **MD5 checksums** — **zero files are downloaded**, and moving duplicates into a Google Drive `Duplicates` folder is an instant server-side move.

#### One-time setup (Google Cloud OAuth)
1. Install the Google Drive dependencies:
   ```bash
   pip3 install -r requirements-gdrive.txt
   ```
2. In [Google Cloud Console](https://console.cloud.google.com/):
   - Create/select a project → **APIs & Services → Library** → enable **Google Drive API**.
   - Go to **APIs & Services → OAuth consent screen** → add yourself as a **Test User**.
   - Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID → Desktop app** → download the JSON and save it as `credentials.json` in this folder.

#### Usage
```bash
# Preview duplicates across all of My Drive (dry-run — moves nothing)
python3 find_gdrive_duplicates.py --report-csv gdrive_duplicates.csv

# Preview only photos & videos inside a specific Drive folder
python3 find_gdrive_duplicates.py --folder-name "Photos" --media-type media

# Create 'Duplicates' folder in Google Drive and move extra copies into it
python3 find_gdrive_duplicates.py --execute

# Undo moves back to their original Drive folders if needed
python3 find_gdrive_duplicates.py --undo gdrive_manifest_YYYYMMDD_HHMMSS.json --execute
```

### 6. Undo moved local files (if needed)

Every `--execute` run writes a `manifest_<timestamp>.json` inside your duplicates folder:

```bash
# Preview undo
python3 find_duplicates.py --undo ~/Pictures/Duplicates/manifest_YYYYMMDD_HHMMSS.json

# Actually restore moved files
python3 find_duplicates.py --undo ~/Pictures/Duplicates/manifest_YYYYMMDD_HHMMSS.json --execute
```

## macOS Permissions (for Apple Photos)

If you use `--include-photos`, macOS privacy protections may require:
1. **Full Disk Access** for your terminal/IDE app (*System Settings → Privacy & Security → Full Disk Access*) so Python can read `~/Pictures/Photos Library.photoslibrary`.
2. **Automation → Photos** permission when prompted on `--execute` (or trigger the prompt upfront with `osascript -e 'tell application "Photos" to get name'`).

## Optional Packages

Everything works out of the box on macOS with zero installs. For even faster `--visual` scans or exotic video formats:

- Faster in-process image visual hashing: `pip3 install -r requirements.txt` (`Pillow` + `pillow-heif`)
- Visual hashing for non-Apple video containers (`.mkv`, `.avi`, `.webm`, `.mts`): `brew install ffmpeg`

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
