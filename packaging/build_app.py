"""Build the desktop app with the platform's native icon."""

import sys
from pathlib import Path

from PyInstaller.__main__ import run

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    icon = {"darwin": "app.icns", "win32": "app.ico"}.get(sys.platform)
    image = root / "src/sound_event_extractor/app.png"
    run([
        "--noconfirm", "--clean", "--windowed",
        "--name", "SoundEventExtractor",
        "--specpath", "build",
        *(["--icon", str(root / "packaging" / icon)] if icon else []),
        "--add-data", f"{image}:sound_event_extractor",
        "--collect-all", "tensorflow",
        "--collect-all", "tensorflow_hub",
        "--collect-all", "tf_keras",
        "--collect-all", "imageio_ffmpeg",
        "packaging/entry_gui.py",
    ])
