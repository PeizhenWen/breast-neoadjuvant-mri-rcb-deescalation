#!/usr/bin/env python3
"""Standalone NBIA DICOM Batch Downloader for study (run ONLY when launching Stage-2 full 3D MRI extraction)."""
import argparse, gzip, json, pathlib, requests

NBIA_DL = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="

def main():
    ap = argparse.ArgumentParser(description="Download DICOM series ZIPs from TCIA NBIA manifest")
    ap.add_argument("--manifest", required=True, help="Path to nbia_*_series_manifest.json.gz")
    ap.add_argument("--out-dir", required=True, help="Target directory on external/large disk")
    ap.add_argument("--modality", default="MR")
    ap.add_argument("--limit", type=int, default=5, help="Max series to download (default=5 smoke test)")
    args = ap.parse_args()
    with gzip.open(args.manifest, "rt", encoding="utf-8") as f:
        series = [s for s in json.load(f) if s.get("Modality") == args.modality][: args.limit]
    out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for s in series:
        uid = s["SeriesInstanceUID"]
        dest = out / f"{uid}.zip"
        if dest.exists(): continue
        r = requests.get(NBIA_DL + uid, stream=True, timeout=180)
        r.raise_for_status()
        with open(dest, "wb") as fout:
            for ch in r.iter_content(1 << 18): fout.write(ch)
        print(f"Downloaded {uid} ({dest.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
