from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import whisper


DEFAULT_MODELS = ("tiny", "base", "small", "medium", "large", "turbo")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_if_valid(source: Path, target: Path, expected_sha256: str) -> bool:
    if not source.exists() or not source.is_file() or source.stat().st_size == 0:
        return False

    if sha256_file(source) != expected_sha256:
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return True


def download_file(url: str, target: Path, expected_sha256: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target.with_suffix(target.suffix + ".download")
    if temp_target.exists():
        temp_target.unlink()

    print(f"Downloading {target.name}")
    with urllib.request.urlopen(url) as response, temp_target.open("wb") as output:
        total = int(response.info().get("Content-Length") or 0)
        downloaded = 0
        last_percent = -1

        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            downloaded += len(chunk)

            if total:
                percent = int(downloaded * 100 / total)
                if percent >= last_percent + 5:
                    print(f"  {percent}%")
                    last_percent = percent

    actual_sha256 = sha256_file(temp_target)
    if actual_sha256 != expected_sha256:
        temp_target.unlink(missing_ok=True)
        raise RuntimeError(
            f"Checksum mismatch for {target.name}: expected {expected_sha256}, got {actual_sha256}"
        )

    temp_target.replace(target)


def ensure_model(model_name: str, models_dir: Path, cache_dir: Path) -> Path:
    if model_name not in whisper._MODELS:
        raise ValueError(f"Unknown Whisper model: {model_name}")

    url = whisper._MODELS[model_name]
    expected_sha256 = url.split("/")[-2]
    file_name = url.rsplit("/", 1)[-1]
    target = models_dir / file_name
    cache_source = cache_dir / file_name

    if copy_if_valid(target, target, expected_sha256):
        print(f"OK {target.name}")
        return target

    if target.exists():
        print(f"Invalid {target.name}; replacing")
        target.unlink()

    if copy_if_valid(cache_source, target, expected_sha256):
        print(f"Copied {target.name} from Whisper cache")
        return target

    download_file(url, target, expected_sha256)
    print(f"OK {target.name}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Whisper models for bundled builds.")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "whisper"))
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()

    seen_files: set[Path] = set()
    for model_name in args.models:
        path = ensure_model(model_name, models_dir, cache_dir)
        seen_files.add(path)

    total_size = sum(path.stat().st_size for path in seen_files)
    print(f"Models ready: {models_dir}")
    print(f"Total model size: {total_size / 1024 / 1024 / 1024:.2f} GB")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Model download failed: {exc}", file=sys.stderr)
        raise
