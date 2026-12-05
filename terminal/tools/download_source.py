"""The "Download source" setting (fork: Hugging Face only).

Upstream offers Automatic / Hugging Face / ModelScope for the Qwen4 files both hosts hold, and Automatic measures the two.  The fork keeps no
network beyond GitHub and Hugging Face (owner's privacy decision), so the setting has two words that both mean Hugging Face (huggingface.co at the
pinned revisions, or the mirror in HF_ENDPOINT chosen on purpose), nothing is measured, and a "modelscope" an upstream build saved reads as Hugging Face.

Where it is kept: ``download-source.json`` beside the user's settings.json (setup.source_home()) (``{"download_source": "auto"}``); ``setup.py
--set-source`` writes it.  Order of precedence: ``--source`` / ``STRATA_SOURCE`` of this run, then the saved setting, then ``auto``.

Nothing here touches the network.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CHOICES = ("auto", "huggingface")
FILE_NAME = "download-source.json"
KEY = "download_source"
_ALIASES = {"hf": "huggingface", "ms": "huggingface", "modelscope": "huggingface"}   # (an upstream choice of ModelScope: Hugging Face here)


def settings_path(home: "str | os.PathLike[str]") -> Path:
    return Path(home) / FILE_NAME


def saved(home: "str | os.PathLike[str] | None") -> str | None:
    """The saved choice, or None (nothing saved, unreadable, or not one of CHOICES)."""
    if not home:
        return None
    try:
        value = str(json.loads(settings_path(home).read_text(encoding="utf-8")).get(KEY, "")).strip().lower()
    except (OSError, ValueError, AttributeError):
        return None
    value = _ALIASES.get(value, value)
    return value if value in CHOICES else None


def save(home: "str | os.PathLike[str]", value: str) -> Path:
    """Write the choice (atomically); ValueError for a word that is not one of CHOICES."""
    word = str(value).strip().lower()
    word = _ALIASES.get(word, word)
    if word not in CHOICES:
        raise ValueError(f"download source must be one of {', '.join(CHOICES)}, not {value!r}")
    path = settings_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({KEY: word}), encoding="utf-8")
    os.replace(tmp, path)
    return path


def effective(asked: str | None, home: "str | os.PathLike[str] | None") -> tuple[str, str]:
    """(choice, where it came from): this run's word (``--source`` / STRATA_SOURCE) first, then the saved setting, then ``auto``."""
    word = (asked or "").strip().lower()
    word = _ALIASES.get(word, word)
    if word in CHOICES and word != "auto":
        return word, "this run's --source"
    if word == "auto":                                  # an explicit "auto" is a choice too: it beats a saved one
        return "auto", "this run's --source"
    kept = saved(home)
    if kept:
        return kept, "the Download source setting"
    return "auto", "the default"
