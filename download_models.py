from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import whisper
from huggingface_hub import snapshot_download

from script import FASTER_MODELS


DEFAULT_OPENAI_MODELS = ("tiny", "base", "small", "medium", "large", "turbo")
DEFAULT_FASTER_MODELS = ("ru-large-v3-turbo",)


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


def ensure_openai_model(model_name: str, models_dir: Path, cache_dir: Path) -> Path:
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


def ensure_faster_model(model_name: str, models_dir: Path) -> Path:
    model_info = FASTER_MODELS.get(model_name)
    if not model_info:
        raise ValueError(f"Unknown Faster-Whisper model: {model_name}")

    target = models_dir / model_info["local_dir"]
    required_file = target / "model.bin"
    if required_file.exists() and required_file.stat().st_size > 0:
        print(f"OK {target.name}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {model_info['repo_id']} -> {target}")
    snapshot_download(
        repo_id=model_info["repo_id"],
        local_dir=target,
        local_dir_use_symlinks=False,
        allow_patterns=[
            "*.bin",
            "*.json",
            "*.txt",
            "vocabulary.*",
            "tokenizer.*",
            "preprocessor_config.json",
        ],
    )

    if not required_file.exists() or required_file.stat().st_size == 0:
        raise RuntimeError(f"Downloaded model is incomplete: {required_file}")

    print(f"OK {target.name}")
    return target


def iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [item for item in path.rglob("*") if item.is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Whisper models for bundled builds.")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "whisper"))
    parser.add_argument("--openai-models", nargs="*", default=DEFAULT_OPENAI_MODELS)
    parser.add_argument("--faster-models", nargs="*", default=DEFAULT_FASTER_MODELS)
    parser.add_argument("--skip-openai", action="store_true")
    parser.add_argument("--skip-faster", action="store_true")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()

    model_paths: set[Path] = set()
    if not args.skip_openai:
        for model_name in args.openai_models:
            model_paths.add(ensure_openai_model(model_name, models_dir, cache_dir))

    if not args.skip_faster:
        for model_name in args.faster_models:
            model_paths.add(ensure_faster_model(model_name, models_dir))

    model_files = [file for path in model_paths for file in iter_files(path)]
    total_size = sum(path.stat().st_size for path in model_files)
    print(f"Models ready: {models_dir}")
    print(f"Total selected model size: {total_size / 1024 / 1024 / 1024:.2f} GB")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Model download failed: {exc}", file=sys.stderr)
        raise
