"""Acquire the UCI AI4I 2020 dataset into data/raw/ and record provenance.

Order of attempts:
  1. Official UCI zip (preferred).
  2. Documented fallback mirror (only if the official host is unreachable).
  3. --from-file PATH : a copy you downloaded manually from the UCI page.
Provenance (source, URL, UTC time, SHA-256, size) is written to data/raw/PROVENANCE.json.
Never silently overwrites an existing raw file; use --force.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maintai import config as C  # noqa: E402
from maintai.data import load_raw, validate_schema  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "maintai-downloader/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing raw file")
    ap.add_argument("--from-file", type=Path, help="use a manually downloaded ai4i2020.csv")
    args = ap.parse_args()

    if C.RAW_PATH.exists() and not args.force:
        print(f"[skip] {C.RAW_PATH} already exists (use --force to replace).")
        return 0
    C.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    source, url, official, errors = None, None, False, []
    if args.from_file:
        shutil.copyfile(args.from_file, C.RAW_PATH)
        source, url = "manual-file", str(args.from_file)
    else:
        try:
            blob = fetch(C.OFFICIAL_ZIP_URL)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                name = next(n for n in z.namelist() if n.lower().endswith("ai4i2020.csv"))
                C.RAW_PATH.write_bytes(z.read(name))
            source, url, official = "official-uci", C.OFFICIAL_ZIP_URL, True
        except Exception as e:  # noqa: BLE001
            errors.append(f"official: {type(e).__name__}: {e}")
            print(f"[warn] official UCI download failed -> {errors[-1]}")
            try:
                C.RAW_PATH.write_bytes(fetch(C.FALLBACK_URL))
                source, url = "fallback-mirror", C.FALLBACK_URL
                print("[warn] using NON-official mirror; re-run where UCI is reachable to verify.")
            except Exception as e2:  # noqa: BLE001
                errors.append(f"fallback: {type(e2).__name__}: {e2}")
                print("[error] all sources failed:", *errors, sep="\n  ")
                return 1

    df = load_raw()
    validate_schema(df)
    prov = {
        "dataset": "AI4I 2020 Predictive Maintenance Dataset (UCI id 601)",
        "official_page": C.OFFICIAL_PAGE,
        "license": "CC BY 4.0",
        "doi": "10.24432/C5HS5C",
        "source_used": source,
        "is_official_source": official,
        "url": url,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filename": C.RAW_FILENAME,
        "size_bytes": C.RAW_PATH.stat().st_size,
        "sha256": sha256(C.RAW_PATH),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "download_errors": errors,
    }
    C.PROVENANCE_PATH.write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
