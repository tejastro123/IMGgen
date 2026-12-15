"""Shared helpers for Lesson 12 evaluation scripts."""
from pathlib import Path
import json

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

def image_files(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)

def folder_counts(root: Path):
    return {name: len(image_files(root / name)) for name in CLASSES}

def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
