from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event, local
from typing import Callable


class _NullTextIO:
    encoding = "utf-8"
    errors = "replace"

    def write(self, text: object) -> int:
        return len(str(text)) if text is not None else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def ensure_std_streams() -> None:
    """PyInstaller --windowed sets stdout/stderr to None; Whisper expects writable streams."""
    if sys.stdout is None:
        sys.stdout = _NullTextIO()  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _NullTextIO()  # type: ignore[assignment]


ensure_std_streams()

import torch
import whisper
from pydub import AudioSegment
from pydub.utils import make_chunks


ProgressCallback = Callable[[str, int | None, int | None], None]
_thread_state = local()

BACKEND_OPENAI = "openai"
BACKEND_FASTER = "faster"
BACKENDS = (BACKEND_OPENAI, BACKEND_FASTER)

OPENAI_MODELS = ("tiny", "base", "small", "medium", "large", "turbo")
FASTER_MODELS = {
    "ru-large-v3-turbo": {
        "repo_id": "dvislobokov/faster-whisper-large-v3-turbo-russian",
        "local_dir": "faster-whisper-large-v3-turbo-russian",
    },
    "large-v3-turbo-ct2": {
        "repo_id": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "local_dir": "faster-whisper-large-v3-turbo-ct2",
    },
    "large-v3": {
        "repo_id": "Systran/faster-whisper-large-v3",
        "local_dir": "faster-whisper-large-v3",
    },
    "distil-large-v3": {
        "repo_id": "Systran/faster-distil-whisper-large-v3",
        "local_dir": "faster-distil-whisper-large-v3",
    },
}
FASTER_MODEL_NAMES = tuple(FASTER_MODELS)


class TranscriptionCancelled(Exception):
    """Raised when transcription is cancelled by the GUI."""


def _bundled_path(name: str) -> Path | None:
    base_dir = getattr(sys, "_MEIPASS", None)
    if not base_dir:
        return None

    path = Path(base_dir) / name
    return path if path.exists() else None


def configure_ffmpeg() -> None:
    """Make bundled or system ffmpeg visible to pydub and Whisper."""
    candidates = [
        os.environ.get("FFMPEG_BINARY"),
        str(_bundled_path("ffmpeg.exe") or ""),
        str(Path(sys.executable).with_name("ffmpeg.exe")),
        str(Path(__file__).resolve().parent / "ffmpeg.exe"),
        shutil.which("ffmpeg"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]

    ffmpeg_path = next((Path(item) for item in candidates if item and Path(item).exists()), None)
    if not ffmpeg_path:
        return

    ffmpeg_dir = str(ffmpeg_path.parent)
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    AudioSegment.converter = str(ffmpeg_path)


def _model_root() -> Path | None:
    candidates = [
        _bundled_path("models"),
        Path(sys.executable).resolve().parent / "models",
        Path(__file__).resolve().parent / "models",
    ]
    return next((path for path in candidates if path and path.exists()), None)


def _emit(
    progress_callback: ProgressCallback | None,
    message: str,
    current: int | None = None,
    total: int | None = None,
) -> None:
    if progress_callback:
        progress_callback(message, current, total)
    else:
        print(message)


def _check_cancel(cancel_event: Event | None) -> None:
    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Операция отменена пользователем.")


def split_audio(
    audio_path: str | Path,
    output_dir: str | Path,
    chunk_length_ms: int = 60_000,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> list[Path]:
    """Split an audio file into temporary WAV chunks."""
    configure_ffmpeg()
    _check_cancel(cancel_event)

    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _emit(progress_callback, "Чтение аудиофайла...")
    audio = AudioSegment.from_file(str(audio_path))
    chunks = make_chunks(audio, chunk_length_ms)

    chunk_paths: list[Path] = []
    total = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        _check_cancel(cancel_event)
        chunk_path = output_dir / f"chunk_{index:04d}.wav"
        chunk.export(str(chunk_path), format="wav")
        chunk_paths.append(chunk_path)
        _emit(progress_callback, f"Подготовлен фрагмент {index}/{total}", index, total)

    return chunk_paths


def _is_cuda_available(backend: str) -> bool:
    if backend == BACKEND_OPENAI:
        return torch.cuda.is_available()

    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_device(device: str = "auto", backend: str = BACKEND_OPENAI) -> str:
    normalized = device.lower().strip()
    if normalized == "auto":
        return "cuda" if _is_cuda_available(backend) else "cpu"
    if normalized == "cuda" and not _is_cuda_available(backend):
        if backend == BACKEND_OPENAI:
            raise RuntimeError("CUDA недоступна для OpenAI Whisper через Torch.")
        raise RuntimeError("CUDA недоступна для Faster-Whisper через CTranslate2.")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("Устройство должно быть auto, cpu или cuda.")
    return normalized


def _normalize_backend(backend: str) -> str:
    normalized = backend.lower().strip()
    if normalized in {"openai", "openai-whisper", "whisper"}:
        return BACKEND_OPENAI
    if normalized in {"faster", "faster-whisper", "ct2", "ctranslate2"}:
        return BACKEND_FASTER
    raise ValueError("Backend должен быть openai или faster.")


def _resolve_faster_model_ref(model_name: str) -> str:
    model_path = Path(model_name)
    if model_path.exists():
        return str(model_path)

    model_info = FASTER_MODELS.get(model_name)
    if not model_info:
        return model_name

    model_root = _model_root()
    if model_root:
        local_dir = model_root / model_info["local_dir"]
        if local_dir.exists():
            return str(local_dir)

    return model_info["repo_id"]


def _load_model(
    backend: str,
    model_name: str,
    resolved_device: str,
    compute_type: str = "default",
    max_workers: int = 1,
):
    if backend == BACKEND_OPENAI:
        model_root = _model_root()
        load_kwargs = {"download_root": str(model_root)} if model_root else {}
        return whisper.load_model(model_name, device=resolved_device, **load_kwargs)

    from faster_whisper import WhisperModel

    model_ref = _resolve_faster_model_ref(model_name)
    model_ref_path = Path(model_ref)
    local_files_only = model_ref_path.exists()
    cpu_threads = 0
    if resolved_device == "cpu" and max_workers > 1:
        cpu_threads = max(1, (os.cpu_count() or 1) // max_workers)

    try:
        return WhisperModel(
            model_ref,
            device=resolved_device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
            download_root=str(_model_root()) if _model_root() else None,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        if resolved_device == "cuda":
            raise RuntimeError(
                "Не удалось запустить Faster-Whisper на CUDA. "
                "Проверьте драйвер NVIDIA, CUDA/cuDNN DLL и compute type "
                f"({compute_type}). Исходная ошибка: {exc}"
            ) from exc
        raise


def _get_thread_model(
    backend: str,
    model_name: str,
    resolved_device: str,
    compute_type: str,
    max_workers: int,
):
    key = (backend, model_name, resolved_device, compute_type, max_workers)
    if getattr(_thread_state, "model_key", None) != key:
        _thread_state.model = _load_model(
            backend,
            model_name,
            resolved_device,
            compute_type=compute_type,
            max_workers=max_workers,
        )
        _thread_state.model_key = key
    return _thread_state.model


def _transcribe_chunk(
    chunk_index: int,
    chunk_path: Path,
    backend: str,
    model_name: str,
    language: str | None,
    resolved_device: str,
    compute_type: str,
    max_workers: int,
    cancel_event: Event | None = None,
) -> tuple[int, str]:
    _check_cancel(cancel_event)
    model = _get_thread_model(backend, model_name, resolved_device, compute_type, max_workers)
    _check_cancel(cancel_event)

    if backend == BACKEND_OPENAI:
        result = model.transcribe(
            str(chunk_path),
            language=language or None,
            fp16=resolved_device == "cuda",
        )
        return chunk_index, result.get("text", "").strip()

    segments, _info = model.transcribe(
        str(chunk_path),
        language=language or None,
        beam_size=5,
        vad_filter=True,
    )
    text = "".join(segment.text for segment in segments).strip()
    return chunk_index, text


def recognize_chunks_whisper(
    chunk_paths: list[Path],
    model_name: str = "small",
    language: str | None = "ru",
    device: str = "auto",
    max_workers: int = 1,
    backend: str = BACKEND_OPENAI,
    compute_type: str = "default",
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> str:
    """Recognize speech from prepared chunks with OpenAI Whisper or Faster-Whisper."""
    _check_cancel(cancel_event)
    if max_workers < 1:
        raise ValueError("Количество потоков должно быть больше нуля.")

    normalized_backend = _normalize_backend(backend)
    resolved_device = resolve_device(device, normalized_backend)
    total = len(chunk_paths)
    workers = min(max_workers, total) if total else 1

    if resolved_device == "cuda" and workers > 1:
        _emit(progress_callback, "CUDA: многопоточность отключена для экономии VRAM.")
        workers = 1

    backend_title = "Faster-Whisper" if normalized_backend == BACKEND_FASTER else "OpenAI Whisper"
    _emit(
        progress_callback,
        f"Загрузка модели {backend_title}: {model_name} ({resolved_device}, {compute_type}), потоков: {workers}...",
    )
    _emit(progress_callback, "Распознавание текста...", 0, total)

    completed = 0
    recognized_by_index: dict[int, str] = {}

    if workers == 1:
        model = _load_model(
            normalized_backend,
            model_name,
            resolved_device,
            compute_type=compute_type,
            max_workers=workers,
        )
        _thread_state.model = model
        _thread_state.model_key = (normalized_backend, model_name, resolved_device, compute_type, workers)

        for index, chunk_path in enumerate(chunk_paths, start=1):
            _check_cancel(cancel_event)
            _emit(progress_callback, f"Распознавание фрагмента {index}/{total}", completed, total)
            _, text = _transcribe_chunk(
                index,
                chunk_path,
                normalized_backend,
                model_name,
                language,
                resolved_device,
                compute_type,
                workers,
                cancel_event,
            )
            recognized_by_index[index] = text
            completed += 1
            _emit(progress_callback, f"Готов фрагмент {index}/{total}", completed, total)
    else:
        _emit(progress_callback, "CPU: каждый поток загрузит свою копию модели.")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _transcribe_chunk,
                    index,
                    chunk_path,
                    normalized_backend,
                    model_name,
                    language,
                    resolved_device,
                    compute_type,
                    workers,
                    cancel_event,
                ): index
                for index, chunk_path in enumerate(chunk_paths, start=1)
            }

            for future in as_completed(futures):
                _check_cancel(cancel_event)
                index, text = future.result()
                recognized_by_index[index] = text
                completed += 1
                _emit(progress_callback, f"Готов фрагмент {index}/{total}", completed, total)

    return "\n".join(
        recognized_by_index[index]
        for index in sorted(recognized_by_index)
        if recognized_by_index[index]
    )


def convert_audio_to_text(
    audio_path: str | Path,
    output_file: str | Path,
    chunk_length_ms: int = 60_000,
    model_name: str = "small",
    language: str | None = "ru",
    device: str = "auto",
    max_workers: int = 1,
    backend: str = BACKEND_OPENAI,
    compute_type: str = "default",
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> str:
    """Split audio, transcribe it, and save UTF-8 text output."""
    audio_path = Path(audio_path)
    output_file = Path(output_file)

    if not audio_path.exists():
        raise FileNotFoundError(f"Файл не найден: {audio_path}")
    if chunk_length_ms <= 0:
        raise ValueError("Длина фрагмента должна быть больше нуля.")
    if max_workers < 1:
        raise ValueError("Количество потоков должно быть больше нуля.")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="audiototext_") as temp_dir:
        chunk_paths = split_audio(
            audio_path,
            temp_dir,
            chunk_length_ms=chunk_length_ms,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        if not chunk_paths:
            raise ValueError("Не удалось подготовить аудиофрагменты.")

        text = recognize_chunks_whisper(
            chunk_paths,
            model_name=model_name,
            language=language,
            device=device,
            max_workers=max_workers,
            backend=backend,
            compute_type=compute_type,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    output_file.write_text(text, encoding="utf-8")
    _emit(progress_callback, f"Текст сохранен: {output_file}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert audio to text with Whisper.")
    parser.add_argument("audio_path", help="Path to the audio file.")
    parser.add_argument("output_file", help="Path to the UTF-8 text output file.")
    parser.add_argument("--chunk-seconds", type=int, default=60)
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", default=BACKEND_OPENAI, choices=BACKENDS)
    parser.add_argument("--compute-type", default="default")
    args = parser.parse_args()

    convert_audio_to_text(
        args.audio_path,
        args.output_file,
        chunk_length_ms=args.chunk_seconds * 1000,
        model_name=args.model,
        language=args.language,
        device=args.device,
        max_workers=args.workers,
        backend=args.backend,
        compute_type=args.compute_type,
    )


if __name__ == "__main__":
    main()
