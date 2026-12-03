"""Word segmentation for word-level encoders (PhoBERT), aligned back to the original text.

PhoBERT was pretrained on text segmented by RDRSegmenter (VnCoreNLP), so it reads the same at
fine-tuning time, as in its paper. :class:`RDRSegmenter` wraps ``py_vncorenlp`` (needs Java);
:func:`align_words` maps the segmenter's words back to character spans of the input, so labels
and answers are still scored on the original syllables.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

__all__ = ["RDRSegmenter", "align_words"]

_VNCORENLP = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/62bbc58fe5d113c898eae112656be97dcf50b3a0"
_VNCORENLP_FILES = (
    "VnCoreNLP-1.2.jar",
    "models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr",
)

_SHARED_MODEL: Any = None


def align_words(text: str, words: list[str]) -> list[tuple[str, int, int]]:
    """``(word, start, end)`` of each segmented ``word`` (syllables joined by ``_``) in ``text``.

    Syllables are matched left to right. A syllable the segmenter rewrote (not found within
    the next 64 characters) gets an empty span at the current position, so alignment never
    fails and never moves backwards.
    """
    out = []
    cursor = 0
    for word in words:
        syllables = [s for s in word.split("_") if s] or [word]
        start = end = None
        for syllable in syllables:
            position = cursor
            while position < len(text) and text[position].isspace():
                position += 1
            if not text.startswith(syllable, position):
                found = text.find(syllable, cursor, cursor + 64 + len(syllable))
                position = found if found >= 0 else position
                if found < 0:
                    syllable = ""
            if start is None:
                start = position
            end = position + len(syllable)
            cursor = end
        out.append((word, start if start is not None else cursor, end or cursor))
    return out


def _ensure_java_home() -> None:
    """Set ``JAVA_HOME`` from the ``java`` on ``PATH`` when it is missing (pyjnius needs it)."""
    import shutil
    import subprocess

    if os.environ.get("JAVA_HOME") or shutil.which("java") is None:
        return
    settings = subprocess.run(
        ["java", "-XshowSettings:properties", "-version"],
        capture_output=True,
        text=True,
        check=False,
    ).stderr
    for line in settings.splitlines():
        key, _, value = line.strip().partition(" = ")
        if key == "java.home" and value:
            os.environ["JAVA_HOME"] = value
            return


class RDRSegmenter:
    """RDRSegmenter through ``py_vncorenlp``, with an on-disk cache of segmented texts.

    Args:
        save_dir: Where the VnCoreNLP model is downloaded (once).
        cache_file: JSON-lines cache of ``{"key", "words"}`` (``None``: memory only).
    """

    def __init__(self, save_dir: str | Path, cache_file: str | Path | None = None) -> None:
        self.save_dir = Path(save_dir).resolve()
        self.cache_file = Path(cache_file) if cache_file else None
        self._model: Any = None
        self._cache: dict[str, list[str]] = {}
        if self.cache_file and self.cache_file.exists():
            with self.cache_file.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    self._cache[row["key"]] = row["words"]

    def _download(self) -> None:
        """Fetch the VnCoreNLP jar and the word-segmentation model (pinned commit)."""
        import urllib.request

        for relative in _VNCORENLP_FILES:
            path = self.save_dir / relative
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            url = f"{_VNCORENLP}/{relative}"
            with urllib.request.urlopen(url, timeout=300) as response:
                partial.write_bytes(response.read())
            partial.replace(path)

    def _load(self) -> Any:
        if self._model is None:
            _ensure_java_home()
            import py_vncorenlp  # optional dependency (pyjnius), needs a Java runtime

            global _SHARED_MODEL
            if _SHARED_MODEL is None:
                # One JVM per process, and its classpath is fixed once it starts: every
                # segmenter (one per task) shares the first VnCoreNLP instance.
                self._download()
                cwd = os.getcwd()  # py_vncorenlp changes the working directory
                try:
                    _SHARED_MODEL = py_vncorenlp.VnCoreNLP(
                        annotators=["wseg"], save_dir=str(self.save_dir)
                    )
                finally:
                    os.chdir(cwd)
            self._model = _SHARED_MODEL
        return self._model

    def words(self, text: str) -> list[str]:
        """Segmented words of ``text`` (syllables of a word joined by ``_``)."""
        key = hashlib.sha256(text.encode()).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        # The Java bridge breaks characters outside the BMP (emoji): stand-ins go through it.
        outside = sorted({c for c in text if ord(c) > 0xFFFF})
        stand_in = {c: chr(0xE000 + i) for i, c in enumerate(outside)}
        back = {v: k for k, v in stand_in.items()}
        safe = "".join(stand_in.get(c, c) for c in text)
        words = (
            [
                "".join(back.get(c, c) for c in w)
                for sentence in self._load().word_segment(safe)
                for w in sentence.split()
            ]
            if text.strip()
            else []
        )
        self._cache[key] = words
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"key": key, "words": words}, ensure_ascii=False) + "\n")
        return words

    def __call__(self, text: str) -> list[tuple[str, int, int]]:
        """``(word, start, end)`` of every word of ``text``."""
        return align_words(text, self.words(text))
