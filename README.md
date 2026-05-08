# AudioToText

GUI application for converting audio files to text with OpenAI Whisper.

## Features

- Tkinter GUI
- bundled `ffmpeg.exe` and `ffprobe.exe` in the PyInstaller build
- offline Whisper model bundling during build
- CPU multithreaded chunk recognition
- CUDA support in single-worker mode
- experimental Faster-Whisper backend with Russian fine-tuned CT2 models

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

Experimental Faster-Whisper Russian model:

```powershell
.\.venv\Scripts\python.exe .\script.py input.mp3 output.txt --backend faster --model ru-large-v3-turbo --compute-type int8 --language ru --workers 2
```

The experimental backend uses `dvislobokov/faster-whisper-large-v3-turbo-russian`, a CTranslate2 model fine-tuned for Russian, through `faster-whisper`.

GPU mode for Faster-Whisper:

```powershell
.\.venv\Scripts\python.exe .\script.py input.mp3 output.txt --backend faster --model ru-large-v3-turbo --device cuda --compute-type int8_float16 --language ru --workers 1
```

For OpenAI Whisper, CUDA depends on the installed Torch build. For Faster-Whisper, CUDA is handled by CTranslate2 and requires compatible NVIDIA driver/CUDA/cuDNN runtime libraries.
