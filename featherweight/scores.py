"""Best score per mode, kept in a small JSON file."""

import json

from .paths import HIGHSCORES


def _read():
    try:
        data = json.loads(HIGHSCORES.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}     # Missing or corrupted file: start from scratch


def best(mode):
    value = _read().get(mode, 0)
    return value if isinstance(value, int) else 0


def submit(mode, score):
    """Record the score. Returns True if it is a new best."""
    if score <= best(mode):
        return False
    data = _read()
    data[mode] = score
    try:
        HIGHSCORES.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError as err:
        print(f"Could not save the high score: {err}")
    return True
