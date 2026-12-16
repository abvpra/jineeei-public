"""The front end lives in static/js/NN-*.js, one page per file, in the order of static/js/manifest.txt. The browser gets them joined as one
classic script at /static/app.js (one global scope, so the split changes nothing at run time)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

STATIC = Path(__file__).parent / "static"
JS = STATIC / "js"
_cache: dict = {"key": None, "text": ""}


def files() -> list[Path]:
    return [JS / n.strip() for n in (JS / "manifest.txt").read_text().splitlines() if n.strip()]


def bundle_text() -> str:
    fs = files()
    key = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in fs)
    if key != _cache["key"]:
        _cache.update(key=key, text="".join(f.read_bytes().decode("utf-8") for f in fs))
    return _cache["text"]


def bundle_hash() -> str:
    return hashlib.sha256(bundle_text().encode("utf-8")).hexdigest()[:10]


def write_app_js(path: Path | None = None) -> Path:
    """Writes the bundle to static/app.js (git-ignored) for the tests that read the file from disk. Atomic, so parallel test workers are safe."""
    path = path or STATIC / "app.js"
    tmp = path.with_suffix(f".js.{os.getpid()}.tmp")
    tmp.write_bytes(bundle_text().encode("utf-8"))
    os.replace(tmp, path)
    return path
