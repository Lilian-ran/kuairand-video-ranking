"""Download and verify the official KuaiRand-Pure archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


OFFICIAL_URL = "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz"
OFFICIAL_MD5 = "0820331067a3784d9691136f772b35a7"
CHUNK_SIZE = 8 * 1024 * 1024


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    downloaded = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "kuairand-rank-research/1.0"}
    if downloaded:
        headers["Range"] = f"bytes={downloaded}-"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        status = getattr(response, "status", 200)
        if downloaded and status != 206:
            downloaded = 0
        mode = "ab" if downloaded and status == 206 else "wb"
        remaining = int(response.headers.get("Content-Length", "0"))
        total = downloaded + remaining if remaining else 0
        last_report = time.monotonic()
        with partial.open(mode) as stream:
            while chunk := response.read(CHUNK_SIZE):
                stream.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                if now - last_report >= 5:
                    if total:
                        print(f"downloaded {downloaded / 2**20:.1f}/{total / 2**20:.1f} MiB")
                    else:
                        print(f"downloaded {downloaded / 2**20:.1f} MiB")
                    last_report = now
    partial.replace(destination)


def validate_members(archive: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if os.path.commonpath([root, target]) != str(root):
            raise RuntimeError(f"unsafe archive member: {member.name}")
        if member.issym() or member.islnk():
            raise RuntimeError(f"links are not allowed in the archive: {member.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    archive_path = output_root / "KuaiRand-Pure.tar.gz"

    if archive_path.exists() and file_md5(archive_path) == OFFICIAL_MD5:
        print(f"using verified archive: {archive_path}")
    else:
        if archive_path.exists():
            raise RuntimeError(
                f"existing archive has unexpected MD5: {archive_path}; move it aside before retrying"
            )
        print(f"downloading {OFFICIAL_URL}")
        download(OFFICIAL_URL, archive_path)

    actual_md5 = file_md5(archive_path)
    if actual_md5 != OFFICIAL_MD5:
        raise RuntimeError(f"MD5 mismatch: expected {OFFICIAL_MD5}, got {actual_md5}")

    extracted_path = output_root / "KuaiRand-Pure"
    if not args.no_extract:
        if extracted_path.exists() and any(extracted_path.iterdir()):
            print(f"using existing extracted directory: {extracted_path}")
        else:
            print(f"extracting into {output_root}")
            with tarfile.open(archive_path, "r:gz") as archive:
                validate_members(archive, output_root)
                archive.extractall(output_root, filter="data")

    metadata = {
        "source_url": OFFICIAL_URL,
        "official_record": "https://zenodo.org/records/10439422",
        "archive": str(archive_path),
        "size_bytes": archive_path.stat().st_size,
        "md5": actual_md5,
        "expected_md5": OFFICIAL_MD5,
        "verified": True,
        "downloaded_or_checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path = output_root / "dataset_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
