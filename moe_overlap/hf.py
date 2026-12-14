"""Listing and downloading files of the gated Hugging Face dataset.

Authentication: the dataset is gated. Requests need a read token from an
account that accepted the dataset terms. In the cloud environment the
network proxy adds the token to requests to huggingface.co, so no token is
handled here. Elsewhere, set HF_TOKEN and it is sent as a Bearer header.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ID = "core12345/MoE_expert_selection_trace"
TREE_URL = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main?recursive=true"
RESOLVE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/"
USER_AGENT = "moe-destination-overlap-analysis"


def _request(url: str) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlparse(url).hostname == "huggingface.co":
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def list_files(timeout: float = 60.0) -> list[dict]:
    """All files of the dataset as [{"path": str, "size": int}], following pagination."""
    url: str | None = TREE_URL
    files: list[dict] = []
    while url:
        with urllib.request.urlopen(_request(url), timeout=timeout) as resp:
            page = json.load(resp)
            link = resp.headers.get("Link", "")
        files += [{"path": e["path"], "size": e.get("size", 0)} for e in page if e.get("type") == "file"]
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    return files


def resolve_url(path: str) -> str:
    return RESOLVE_URL + urllib.parse.quote(path)


def download_one(path: str, size: int, dest_root: Path, retries: int = 4, timeout: float = 300.0) -> str:
    """Download one dataset file to dest_root/path. Skips files already complete."""
    dest = dest_root / path
    if dest.exists() and (size <= 0 or dest.stat().st_size == size):
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(resolve_url(path)), timeout=timeout) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if size > 0 and tmp.stat().st_size != size:
                raise OSError(f"size mismatch: got {tmp.stat().st_size}, expected {size}")
            tmp.replace(dest)
            return "downloaded"
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                body = err.read().decode("utf-8", "replace")[:300]
                raise PermissionError(f"HTTP {err.code} for {path}: {body}") from None
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, OSError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def download(items: list[tuple[str, int]], dest_root: Path, workers: int = 8) -> dict[str, int]:
    """Download (path, size) items in parallel. Returns counts per outcome."""
    counts = {"downloaded": 0, "skipped": 0}
    total = len(items)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_one, p, s, dest_root): p for p, s in items}
        for fut in as_completed(futures):
            counts[fut.result()] += 1  # re-raises PermissionError and download failures
            done += 1
            if done % 50 == 0 or done == total:
                print(f"  {done}/{total} files ({counts['downloaded']} downloaded, {counts['skipped']} already present)",
                      file=sys.stderr, flush=True)
    return counts
