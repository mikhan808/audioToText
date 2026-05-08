from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from script import (
    BACKEND_FASTER,
    BACKEND_OPENAI,
    FASTER_MODEL_NAMES,
    OPENAI_MODELS,
    TranscriptionCancelled,
    convert_audio_to_text,
)


BACKEND_LABELS = {
    "Faster-Whisper RU": BACKEND_FASTER,
    "OpenAI Whisper": BACKEND_OPENAI,
}
BACKEND_NAMES_BY_VALUE = {value: label for label, value in BACKEND_LABELS.items()}
DEVICE_LABELS = {
    "Авто": "auto",
    "CPU": "cpu",
    "CUDA": "cuda",
}
COMPUTE_TYPES = ("int8", "int8_float16", "float16", "float32", "default")


class AudioToTextApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        self.title("AudioToText")
        self.geometry("900x620")
        self.minsize(820, 560)

        self.worker: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.last_output_path: Path | None = None

        self.audio_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.backend_var = tk.StringVar(value=BACKEND_NAMES_BY_VALUE[BACKEND_FASTER])
        self.model_var = tk.StringVar(value=FASTER_MODEL_NAMES[0])
        self.language_var = tk.StringVar(value="ru")
        self.chunk_seconds_var = tk.IntVar(value=60)
        self.workers_var = tk.IntVar(value=1)
        self.device_var = tk.StringVar(value="Авто")
        self.compute_type_var = tk.StringVar(value="int8")
        self.status_var = tk.StringVar(value="Готово")

        self._build_ui()
        self.after(100, self._poll_events)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        form = ttk.Frame(self, padding=16)
        form.grid(row=0, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Аудиофайл").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=6)
        ttk.Entry(form, textvariable=self.audio_var).grid(row=0, column=1, sticky="ew", pady=6)
        ttk.Button(form, text="Выбрать...", command=self._choose_audio).grid(row=0, column=2, padx=(8, 0), pady=6)

        ttk.Label(form, text="Текстовый файл").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=6)
        ttk.Entry(form, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", pady=6)
        ttk.Button(form, text="Сохранить как...", command=self._choose_output).grid(row=1, column=2, padx=(8, 0), pady=6)

        options = ttk.Frame(form)
        options.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        for column in range(8):
            options.columnconfigure(column, weight=1 if column in {1, 3, 5, 7} else 0)

        ttk.Label(options, text="Backend").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        backend_box = ttk.Combobox(
            options,
            textvariable=self.backend_var,
            values=tuple(BACKEND_LABELS.keys()),
            state="readonly",
            width=18,
        )
        backend_box.grid(row=0, column=1, sticky="w", padx=(0, 16), pady=4)
        backend_box.bind("<<ComboboxSelected>>", self._on_backend_changed)

        ttk.Label(options, text="Модель").grid(row=0, column=2, sticky="w", padx=(0, 8), pady=4)
        self.model_box = ttk.Combobox(
            options,
            textvariable=self.model_var,
            values=FASTER_MODEL_NAMES,
            state="readonly",
            width=28,
        )
        self.model_box.grid(row=0, column=3, sticky="w", padx=(0, 16), pady=4)

        ttk.Label(options, text="Compute").grid(row=0, column=4, sticky="w", padx=(0, 8), pady=4)
        ttk.Combobox(
            options,
            textvariable=self.compute_type_var,
            values=COMPUTE_TYPES,
            state="readonly",
            width=12,
        ).grid(row=0, column=5, sticky="w", padx=(0, 16), pady=4)

        ttk.Label(options, text="Устройство").grid(row=0, column=6, sticky="w", padx=(0, 8), pady=4)
        self.device_box = ttk.Combobox(
            options,
            textvariable=self.device_var,
            values=tuple(DEVICE_LABELS.keys()),
            state="readonly",
            width=10,
        )
        self.device_box.grid(row=0, column=7, sticky="w", pady=4)
        self.device_box.bind("<<ComboboxSelected>>", self._on_device_changed)

        ttk.Label(options, text="Язык").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(options, textvariable=self.language_var, width=8).grid(row=1, column=1, sticky="w", padx=(0, 16), pady=4)

        ttk.Label(options, text="Фрагмент, сек").grid(row=1, column=2, sticky="w", padx=(0, 8), pady=4)
        ttk.Spinbox(
            options,
            from_=10,
            to=600,
            increment=10,
            textvariable=self.chunk_seconds_var,
            width=8,
        ).grid(row=1, column=3, sticky="w", padx=(0, 16), pady=4)

        ttk.Label(options, text="Потоки CPU").grid(row=1, column=4, sticky="w", padx=(0, 8), pady=4)
        ttk.Spinbox(
            options,
            from_=1,
            to=8,
            increment=1,
            textvariable=self.workers_var,
            width=8,
        ).grid(row=1, column=5, sticky="w", padx=(0, 16), pady=4)

        actions = ttk.Frame(self, padding=(16, 0, 16, 12))
        actions.grid(row=1, column=0, sticky="ew")
        actions.columnconfigure(3, weight=1)

        self.start_button = ttk.Button(actions, text="Начать", command=self._start)
        self.start_button.grid(row=0, column=0, sticky="w", padx=(0, 8))

        self.cancel_button = ttk.Button(actions, text="Отмена", command=self._cancel, state="disabled")
        self.cancel_button.grid(row=0, column=1, sticky="w", padx=(0, 8))

        self.open_output_button = ttk.Button(actions, text="Открыть текст", command=self._open_output, state="disabled")
        self.open_output_button.grid(row=0, column=2, sticky="w")

        ttk.Label(actions, textvariable=self.status_var).grid(row=0, column=3, sticky="e")

        log_frame = ttk.Frame(self, padding=(16, 0, 16, 12))
        log_frame.grid(row=2, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, height=12, wrap="word", state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        progress_frame = ttk.Frame(self, padding=(16, 0, 16, 16))
        progress_frame.grid(row=3, column=0, sticky="ew")
        progress_frame.columnconfigure(0, weight=1)

        self.progress = ttk.Progressbar(progress_frame, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew")

    def _on_backend_changed(self, _event: object | None = None) -> None:
        backend = BACKEND_LABELS.get(self.backend_var.get(), BACKEND_FASTER)
        if backend == BACKEND_FASTER:
            self.model_box.configure(values=FASTER_MODEL_NAMES)
            self.model_var.set(FASTER_MODEL_NAMES[0])
        else:
            self.model_box.configure(values=OPENAI_MODELS)
            self.model_var.set("turbo")
            self.compute_type_var.set("default")
        self._adjust_compute_type()

    def _on_device_changed(self, _event: object | None = None) -> None:
        self._adjust_compute_type()

    def _adjust_compute_type(self) -> None:
        backend = BACKEND_LABELS.get(self.backend_var.get(), BACKEND_FASTER)
        if backend != BACKEND_FASTER:
            return

        device = DEVICE_LABELS.get(self.device_var.get(), "auto")
        compute_type = self.compute_type_var.get()
        if device == "cuda" and compute_type in {"int8", "default"}:
            self.compute_type_var.set("int8_float16")
        elif device in {"auto", "cpu"} and compute_type in {"float16", "int8_float16"}:
            self.compute_type_var.set("int8")

    def _choose_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=[
                ("Аудиофайлы", "*.mp3 *.wav *.m4a *.ogg *.flac *.aac *.wma"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return

        self.audio_var.set(path)
        audio_path = Path(path)
        if not self.output_var.get():
            self.output_var.set(str(audio_path.with_suffix(".txt")))

    def _choose_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Куда сохранить текст",
            defaultextension=".txt",
            filetypes=[("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
        )
        if path:
            self.output_var.set(path)

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        try:
            audio_path, output_path, chunk_seconds, workers = self._validate_inputs()
        except ValueError as exc:
            messagebox.showerror("AudioToText", str(exc))
            return

        self.cancel_event.clear()
        self.progress.configure(value=0, maximum=100)
        self._clear_log()
        self._set_running(True)
        self.last_output_path = output_path

        backend = BACKEND_LABELS.get(self.backend_var.get(), BACKEND_FASTER)
        model_name = self.model_var.get()
        language = self.language_var.get().strip() or None
        device = DEVICE_LABELS.get(self.device_var.get(), "auto")
        compute_type = self.compute_type_var.get()

        self.worker = threading.Thread(
            target=self._run_transcription,
            args=(audio_path, output_path, chunk_seconds, workers, backend, model_name, language, device, compute_type),
            daemon=True,
        )
        self.worker.start()

    def _validate_inputs(self) -> tuple[Path, Path, int, int]:
        audio_text = self.audio_var.get().strip()
        output_text = self.output_var.get().strip()

        if not audio_text:
            raise ValueError("Выберите аудиофайл.")
        if not output_text:
            raise ValueError("Укажите файл для сохранения текста.")

        audio_path = Path(audio_text)
        output_path = Path(output_text)
        if not audio_path.exists():
            raise ValueError("Выберите существующий аудиофайл.")

        try:
            chunk_seconds = int(self.chunk_seconds_var.get())
        except (TypeError, tk.TclError):
            raise ValueError("Длина фрагмента должна быть числом.") from None

        try:
            workers = int(self.workers_var.get())
        except (TypeError, tk.TclError):
            raise ValueError("Количество потоков должно быть числом.") from None

        if chunk_seconds <= 0:
            raise ValueError("Длина фрагмента должна быть больше нуля.")
        if workers <= 0:
            raise ValueError("Количество потоков должно быть больше нуля.")

        return audio_path, output_path, chunk_seconds, workers

    def _run_transcription(
        self,
        audio_path: Path,
        output_path: Path,
        chunk_seconds: int,
        workers: int,
        backend: str,
        model_name: str,
        language: str | None,
        device: str,
        compute_type: str,
    ) -> None:
        def progress_callback(message: str, current: int | None, total: int | None) -> None:
            self.events.put(("log", message))
            if current is not None and total:
                self.events.put(("progress", (current, total)))

        try:
            convert_audio_to_text(
                audio_path,
                output_path,
                chunk_length_ms=chunk_seconds * 1000,
                model_name=model_name,
                language=language,
                device=device,
                max_workers=workers,
                backend=backend,
                compute_type=compute_type,
                progress_callback=progress_callback,
                cancel_event=self.cancel_event,
            )
        except TranscriptionCancelled as exc:
            self.events.put(("cancelled", str(exc)))
        except Exception as exc:
            self.events.put(("error", str(exc)))
        else:
            self.events.put(("done", output_path))

    def _cancel(self) -> None:
        self.cancel_event.set()
        self.status_var.set("Остановка после текущего шага...")
        self.cancel_button.configure(state="disabled")

    def _poll_events(self) -> None:
        while True:
            try:
                event_name, payload = self.events.get_nowait()
            except queue.Empty:
                break

            if event_name == "log":
                self._append_log(str(payload))
                self.status_var.set(str(payload))
            elif event_name == "progress":
                current, total = payload
                self.progress.configure(maximum=total, value=current)
            elif event_name == "done":
                self._set_running(False)
                self.status_var.set("Готово")
                self.open_output_button.configure(state="normal")
                self._append_log(f"Готово: {payload}")
            elif event_name == "cancelled":
                self._set_running(False)
                self.status_var.set("Отменено")
                self._append_log(str(payload))
            elif event_name == "error":
                self._set_running(False)
                self.status_var.set("Ошибка")
                self._append_log(str(payload))
                messagebox.showerror("AudioToText", str(payload))

        self.after(100, self._poll_events)

    def _set_running(self, is_running: bool) -> None:
        self.start_button.configure(state="disabled" if is_running else "normal")
        self.cancel_button.configure(state="normal" if is_running else "disabled")

    def _append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _open_output(self) -> None:
        output_path = self.last_output_path or Path(self.output_var.get().strip())
        if output_path.exists():
            os.startfile(output_path)


def main() -> None:
    app = AudioToTextApp()
    app.mainloop()


if __name__ == "__main__":
    main()
