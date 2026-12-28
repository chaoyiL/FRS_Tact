"""Download one weight format per backbone from a live, anonymous Hub listing.

Only metadata is fetched with --dry-run. Every real download is pinned to the
listed commit and checked against its byte size and available LFS SHA256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import requests


MODEL_REPOS = {
    "dinov2-small": "facebook/dinov2-small",
    "siglip-so400m-patch14-384": "google/siglip-so400m-patch14-384",
    "t5-v1_1-xxl": "google/t5-v1_1-xxl",
}
DEFAULT_ASSET_ROOT = "~/ckpt/VLA-Touch-FRS-Tact/pretrained"
METADATA_FILES = {
    "config.json", "preprocessor_config.json", "processor_config.json",
    "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "spiece.model",
    "sentencepiece.bpe.model", "tokenizer.model", "vocab.json", "vocab.txt",
    "merges.txt", "README.md", "LICENSE", "LICENSE.txt",
}


@dataclass(frozen=True)
class DownloadPlan:
    name: str
    repo_id: str
    revision: str
    weight_format: str
    files: dict[str, int]
    sha256: dict[str, str] = field(default_factory=dict)


def _weight_files(names, single, index, shard_pattern):
    if single in names:
        return [single]
    if index not in names:
        return []
    shards = {name: match for name in names if (match := re.fullmatch(shard_pattern, name))}
    numbers = sorted(int(match[1]) for match in shards.values())
    totals = {int(match[2]) for match in shards.values()}
    if totals != {len(shards)} or numbers != list(range(1, len(shards) + 1)):
        raise ValueError(f"Incomplete or inconsistent weight shards for {index}")
    return [index, *sorted(shards)]


def select_files(siblings):
    """Select standard Transformers weights, configs and tokenizers, without duplicates."""
    sizes = {item.rfilename: item.size for item in siblings}
    names = set(sizes)
    if "config.json" not in names:
        raise ValueError("Repository is missing config.json")
    weights = _weight_files(
        names, "model.safetensors", "model.safetensors.index.json",
        r"model-(\d+)-of-(\d+)\.safetensors",
    )
    weight_format = "safetensors"
    if not weights:
        weights = _weight_files(
            names, "pytorch_model.bin", "pytorch_model.bin.index.json",
            r"pytorch_model-(\d+)-of-(\d+)\.bin",
        )
        weight_format = "pytorch"
    if not weights:
        raise ValueError("Repository has no supported safetensors or PyTorch weights")
    selected = {name: sizes[name] for name in [*sorted(names & METADATA_FILES), *weights]}
    for name, size in selected.items():
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"Missing or invalid repository file size: {name}")
    return weight_format, selected


def build_plan(name, api):
    repo_id = MODEL_REPOS[name]
    info = api.model_info(repo_id=repo_id, files_metadata=True, token=False)
    if not info.sha:
        raise ValueError(f"Repository listing did not provide a commit: {repo_id}")
    weight_format, files = select_files(info.siblings)
    hashes = {}
    for item in info.siblings:
        lfs = getattr(item, "lfs", None)
        digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if item.rfilename in files and digest:
            hashes[item.rfilename] = digest
    return DownloadPlan(name, repo_id, info.sha, weight_format, files, hashes)


def _verified_file(path, expected_size, sha256):
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    if not sha256:
        return True
    digest = hashlib.sha256()
    completed, last_report = 0, time.monotonic()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            digest.update(chunk)
            completed += len(chunk)
            if time.monotonic() - last_report >= 10:
                print(f"VERIFY {path.parent.name}/{path.name}: {completed}/{expected_size} bytes", flush=True)
                last_report = time.monotonic()
    return digest.hexdigest() == sha256


def download_http(url, target, expected_size, *, sha256=None, session=None, retries=4):
    """GET directly: mirror redirects need no Hub HEAD metadata or implicit credentials."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".incomplete")
    label = f"{target.parent.name}/{target.name}"
    if _verified_file(target, expected_size, sha256):
        print(f"EXISTS {label}: {expected_size} bytes verified", flush=True)
        return
    if partial.is_file() and partial.stat().st_size == expected_size:
        if _verified_file(partial, expected_size, sha256):
            partial.replace(target)
            return
        partial.unlink()
    owned_session = session is None
    if owned_session:
        session = requests.Session()
        # Disables proxy environment variables and .netrc authentication on redirects.
        session.trust_env = False
    try:
        for attempt in range(retries + 1):
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset > expected_size:
                offset = 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                with session.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(15, 60)) as response:
                    status = response.status_code
                    if status in (408, 429) or 500 <= status < 600:
                        raise requests.ConnectionError("Transient HTTP response")
                    if status not in (200, 206):
                        raise RuntimeError(f"Download HTTP {status} for {label}")
                    if status == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if (not match or int(match[1]) != offset or int(match[3]) != expected_size
                                or not offset <= int(match[2]) < expected_size):
                            raise RuntimeError(f"Invalid Content-Range while resuming {label}")
                        mode = "ab" if offset else "wb"
                    else:
                        if offset:
                            print(f"RESTART {label}: server returned 200 instead of a byte range", flush=True)
                        offset, mode = 0, "wb"
                    completed, last_report = offset, time.monotonic()
                    print(f"TRANSFER {label}: {completed}/{expected_size} bytes", flush=True)
                    with partial.open(mode) as stream:
                        for chunk in response.iter_content(chunk_size=1024**2):
                            if not chunk:
                                continue
                            completed += len(chunk)
                            if completed > expected_size:
                                raise RuntimeError(f"Download exceeds expected size for {label}")
                            stream.write(chunk)
                            if time.monotonic() - last_report >= 10:
                                print(f"PROGRESS {label}: {completed}/{expected_size} bytes ({completed / expected_size:.1%})", flush=True)
                                last_report = time.monotonic()
                    if completed != expected_size:
                        raise requests.ConnectionError("Incomplete response body")
                if not _verified_file(partial, expected_size, sha256):
                    partial.unlink()
                    raise RuntimeError(f"Download SHA256 mismatch for {label}; incomplete file discarded")
                partial.replace(target)
                return
            except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
                # A disconnect can arrive after the final data chunk has been written.
                if partial.is_file() and partial.stat().st_size == expected_size:
                    if _verified_file(partial, expected_size, sha256):
                        partial.replace(target)
                        return
                    partial.unlink()
                    raise RuntimeError(f"Download SHA256 mismatch for {label}; incomplete file discarded") from None
                if attempt == retries:
                    raise RuntimeError(f"Download interrupted for {label} after {retries + 1} attempts; incomplete file retained") from None
                print(f"RETRY {label}: attempt {attempt + 2}/{retries + 1}; resuming available bytes", flush=True)
                time.sleep(min(2**attempt, 8))
    finally:
        if owned_session:
            session.close()


def download_plan(plan, asset_root, endpoint, *, fetch=None):
    destination = Path(asset_root).expanduser() / plan.name
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected_size in plan.files.items():
        target = destination / name
        print(f"START {plan.name}/{name}: {expected_size} bytes", flush=True)
        if fetch is None:
            url = f"{endpoint.rstrip('/')}/{plan.repo_id}/resolve/{quote(plan.revision, safe='')}/{quote(name, safe='/')}"
            download_http(url, target, expected_size, sha256=plan.sha256.get(name))
        else:
            fetch(
                repo_id=plan.repo_id,
                filename=name,
                revision=plan.revision,
                local_dir=str(destination),
                endpoint=endpoint,
                token=False,
                force_download=target.is_file() and target.stat().st_size != expected_size,
            )
        actual_size = target.stat().st_size if target.is_file() else None
        if actual_size != expected_size:
            raise RuntimeError(
                f"Download size mismatch for {target}: expected {expected_size}, got {actual_size}"
            )
        print(f"DONE {plan.name}/{name}: {actual_size} bytes verified", flush=True)
    manifest = {
        "repo_id": plan.repo_id,
        "revision": plan.revision,
        "endpoint": endpoint,
        "weight_format": plan.weight_format,
        "files": plan.files,
        "sha256": plan.sha256,
    }
    (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=os.environ.get("VLATOUCH_ASSET_ROOT", DEFAULT_ASSET_ROOT))
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--models", nargs="+", choices=MODEL_REPOS, default=list(MODEL_REPOS))
    parser.add_argument("--dry-run", action="store_true", help="Fetch repository metadata and show selected files without downloading weights")
    args = parser.parse_args(argv)

    # Set this before importing Hub, and also pass token=False on every request.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi

    endpoint = args.endpoint.rstrip("/")
    api = HfApi(endpoint=endpoint, token=False)
    for name in args.models:
        plan = build_plan(name, api)
        gib = sum(plan.files.values()) / 1024**3
        print(f"{plan.name}: {plan.repo_id}@{plan.revision} | {plan.weight_format} | {gib:.2f} GiB")
        for filename, size in plan.files.items():
            print(f"  {filename} ({size:,} bytes)")
        if not args.dry_run:
            destination = download_plan(plan, args.asset_root, endpoint)
            print(f"Verified {len(plan.files)} files in {destination}")


if __name__ == "__main__":
    main()
