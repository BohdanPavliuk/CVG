"""Fetch the CVG datasets bundle from Google Drive.

Run from the repo root:

    uv run python scripts/download_data.py

This downloads a public zip containing the raw UCI Online Retail CSV and
the SyntheRela Rossmann subsample, then places the files under
``data/raw/`` in the layout expected by ``src/prepare_data_uci.py`` and
``src/prepare_data_rossmann.py``:

    data/raw/uci_retail/online_retail.csv
    data/raw/rossmann/historical.csv
    data/raw/rossmann/store.csv
"""

from __future__ import annotations

import http.cookiejar
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

DRIVE_FILE_ID = "1YdPb0k7qkQBbJscifSEtweO_K_dIrrtg"
_BASE_URL = f"https://drive.google.com/uc?export=download&id={DRIVE_FILE_ID}"


def _download_drive(file_id: str, out_path: Path) -> None:
    """Download a public Google Drive file, handling the confirm-token interstitial."""
    cookies = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookies))

    print(f"[download] {_BASE_URL}", flush=True)
    resp = opener.open(_BASE_URL)
    data = resp.read()

    if b"<html" in data[:200].lower() and b"confirm=" in data:
        match = re.search(rb"confirm=([0-9A-Za-z_-]+)", data)
        if match is None:
            sys.exit("[download] failed to parse Drive confirm token.")
        token = match.group(1).decode()
        retry_url = f"{_BASE_URL}&confirm={token}"
        print("[download] retry with confirm token", flush=True)
        resp = opener.open(retry_url)
        data = resp.read()

    out_path.write_bytes(data)
    print(f"[download] wrote {out_path} ({len(data):,} bytes)")


def _extract(zip_path: Path, dest_root: Path) -> None:
    """Extract zip and copy the three CSVs into the layout the prep scripts expect."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_path)

        try:
            uci_src = next(tmp_path.rglob("uci/online_retail.csv"))
            ross_hist_src = next(tmp_path.rglob("rossmann/historical.csv"))
            ross_store_src = next(tmp_path.rglob("rossmann/store.csv"))
        except StopIteration:
            sys.exit(
                "[extract] expected files not found in zip. Layout should be:\n"
                "    <root>/uci/online_retail.csv\n"
                "    <root>/rossmann/historical.csv\n"
                "    <root>/rossmann/store.csv"
            )

        uci_out = dest_root / "uci_retail"
        ross_out = dest_root / "rossmann"
        uci_out.mkdir(parents=True, exist_ok=True)
        ross_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(uci_src, uci_out / "online_retail.csv")
        shutil.copy2(ross_hist_src, ross_out / "historical.csv")
        shutil.copy2(ross_store_src, ross_out / "store.csv")
        print(f"[extract] {uci_out / 'online_retail.csv'}")
        print(f"[extract] {ross_out / 'historical.csv'}")
        print(f"[extract] {ross_out / 'store.csv'}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "cvg_datasets.zip"
        _download_drive(DRIVE_FILE_ID, zip_path)
        _extract(zip_path, RAW)


if __name__ == "__main__":
    main()
