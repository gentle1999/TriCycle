"""Resume a public literature asset using verified HTTP byte ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def download(url: str, path: Path, size: int, md5: str, workers: int = 8) -> dict:
    """Keep interrupted transfers and validate the complete publisher checksum."""
    chunk_size = 1024 * 1024
    chunks = path.with_name(path.name + ".chunks")
    chunks.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size == size and hashlib.md5(path.read_bytes()).hexdigest() == md5:
            return {"path": str(path), "bytes": size, "md5": md5, "already_verified": True}
        partial = path.with_name(path.name + ".incomplete-direct")
        if partial.exists():
            raise ValueError("Both an unverified target and a preserved direct transfer exist")
        path.rename(partial)
        with partial.open("rb") as handle:
            index = 0
            while block := handle.read(chunk_size):
                if len(block) == chunk_size:
                    (chunks / f"{index:06}.bin").write_bytes(block)
                index += 1

    def retrieve(index):
        start = index * chunk_size
        end = min(size, start + chunk_size) - 1
        target = chunks / f"{index:06}.bin"
        if target.exists() and target.stat().st_size == end - start + 1:
            return
        last_error = None
        for attempt in range(4):
            try:
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "DA-research/1.0"}
                )
                with urllib.request.urlopen(request, timeout=45) as response:
                    expected = f"bytes {start}-{end}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected Content-Range: {response.headers}")
                    content = response.read(end - start + 2)
                if len(content) != end - start + 1:
                    raise ValueError("Incomplete byte range")
                target.write_bytes(content)
                return
            except Exception as error:
                last_error = error
                time.sleep(attempt + 1)
        raise RuntimeError(f"Range {start}-{end}: {last_error}")

    total = (size + chunk_size - 1) // chunk_size
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(retrieve, i) for i in range(total)]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 20 == 0 or completed == total:
                print(json.dumps({"file": path.name, "ranges": completed, "total": total}), flush=True)
    digest = hashlib.md5()
    staging = path.with_name(path.name + ".assembling")
    with staging.open("wb") as handle:
        for i in range(total):
            content = (chunks / f"{i:06}.bin").read_bytes()
            digest.update(content)
            handle.write(content)
    if digest.hexdigest() != md5 or staging.stat().st_size != size:
        raise ValueError("Publisher checksum or size mismatch; assembled file not promoted")
    staging.rename(path)
    result = {
        "path": str(path), "url": url, "bytes": size, "md5": md5,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "method": "Verified HTTP byte ranges; publisher full-file MD5 and size checked",
    }
    path.with_name(path.name + ".acquisition.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--md5", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(download(args.url, args.out, args.size, args.md5, args.workers)))
