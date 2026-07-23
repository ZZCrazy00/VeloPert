"""Download the L1000 MDMT pretrain h5ad archive from Zenodo in chunks."""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


URL = "https://zenodo.org/api/records/17182939/files/l1000_mdmt_268022_pretrain.zip/content"
FILE_SIZE = 2_227_371_960
MD5 = "0aed4fd9668eec21dce45533b1229030"
CHUNK_SIZE = 64 * 1024 * 1024


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_range(index: int, start: int, end: int, out: Path, retries: int) -> str:
    expected = end - start + 1
    if out.exists() and out.stat().st_size == expected:
        return f"chunk{index:02d} cached"

    tmp = out.with_suffix(out.suffix + ".tmp")
    for attempt in range(1, retries + 1):
        if tmp.exists():
            tmp.unlink()
        request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    handle.write(block)
            got = tmp.stat().st_size
            if got == expected:
                os.replace(tmp, out)
                return f"chunk{index:02d} done"
            raise IOError(f"expected {expected} bytes, got {got}")
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise RuntimeError(f"chunk{index:02d} failed after {retries} attempts: {exc}") from exc
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"chunk{index:02d} failed")


def chunks() -> list[tuple[int, int, int]]:
    result = []
    for index, start in enumerate(range(0, FILE_SIZE, CHUNK_SIZE)):
        end = min(start + CHUNK_SIZE - 1, FILE_SIZE - 1)
        result.append((index, start, end))
    return result


def assemble(chunk_dir: Path, output: Path) -> None:
    tmp = output.with_suffix(output.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    with tmp.open("wb") as out_handle:
        for index, start, end in chunks():
            chunk = chunk_dir / f"chunk{index:02d}.bin"
            expected = end - start + 1
            if not chunk.exists() or chunk.stat().st_size != expected:
                raise RuntimeError(f"bad chunk {chunk}: expected {expected} bytes")
            with chunk.open("rb") as in_handle:
                for block in iter(lambda: in_handle.read(8 * 1024 * 1024), b""):
                    out_handle.write(block)
    got_size = tmp.stat().st_size
    if got_size != FILE_SIZE:
        raise RuntimeError(f"bad assembled size: expected {FILE_SIZE}, got {got_size}")
    got_md5 = md5sum(tmp)
    if got_md5 != MD5:
        raise RuntimeError(f"bad md5: expected {MD5}, got {got_md5}")
    os.replace(tmp, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_dir", type=Path, default=Path("data/pretrain_zenodo_chunks64"))
    parser.add_argument("--output", type=Path, default=Path("data/l1000_mdmt_268022_pretrain.zip"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()

    args.chunk_dir.mkdir(parents=True, exist_ok=True)
    jobs = chunks()
    print(f"Downloading {len(jobs)} chunks from Zenodo with {args.workers} workers")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                download_range,
                index,
                start,
                end,
                args.chunk_dir / f"chunk{index:02d}.bin",
                args.retries,
            ): index
            for index, start, end in jobs
        }
        done = 0
        for future in as_completed(futures):
            print(future.result(), flush=True)
            done += 1
            print(f"progress {done}/{len(jobs)}", flush=True)

    print("Assembling archive", flush=True)
    assemble(args.chunk_dir, args.output)
    print(f"Wrote {args.output} ({FILE_SIZE} bytes, md5 {MD5})", flush=True)


if __name__ == "__main__":
    main()
