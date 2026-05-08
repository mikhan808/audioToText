# AudioToText

GUI application for converting audio files to text with OpenAI Whisper.

## Features

- Tkinter GUI
- bundled `ffmpeg.exe` and `ffprobe.exe` in the PyInstaller build
- offline Whisper model bundling during build
- CPU multithreaded chunk recognition
- CUDA support in single-worker mode

## Build

Run from PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build_exe.ps1
```

The build script installs dependencies, verifies/downloads Whisper models into `models`, and creates:

```text
dist\AudioToText\AudioToText.exe
```

The generated `dist`, `build`, `.venv`, and `models` folders are not stored in git because they are large generated artifacts.

## CLI

```powershell
.\.venv\Scripts\python.exe .\script.py input.mp3 output.txt --model turbo --language ru --workers 2
```
