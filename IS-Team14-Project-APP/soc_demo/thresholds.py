"""Persist operator overrides for the SecBERT classification thresholds."""
import json
import os
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Lock

from django.conf import settings

THRESHOLDS_FILENAME = "secbert-thresholds.json"
_process_lock = Lock()


class ThresholdConfigurationError(RuntimeError):
    """The checkpoint defaults or threshold overrides could not be used."""


def _checkpoint_thresholds():
    try:
        metadata_path = Path(settings.SECBERT_CHECKPOINT) / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        from gateway.model import checkpoint_settings

        labels, thresholds, _, _ = checkpoint_settings(metadata)
    except ImportError as exc:
        raise ThresholdConfigurationError(
            "Could not load the SecBERT configuration. Check the training repository path."
        ) from exc
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ThresholdConfigurationError(
            "Could not load the SecBERT threshold defaults. Check the checkpoint metadata."
        ) from exc
    defaults = dict(zip(labels, thresholds, strict=True))
    if "sql_injection" in defaults:
        defaults["sql_injection"] = settings.SQL_INJECTION_THRESHOLD
    return defaults


def _is_valid_percent(percent):
    return type(percent) is int and 0 <= percent <= 100 and percent % 5 == 0


@contextmanager
def _lock(path):
    # Lock a separate file so replacing the JSON leaves the lock in place.
    with _process_lock, path.with_suffix(".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            from fcntl import LOCK_EX, flock

            flock(handle.fileno(), LOCK_EX)
        yield


def _load_percentages(path):
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise ThresholdConfigurationError(f"{THRESHOLDS_FILENAME} contains invalid JSON.") from exc
    if not isinstance(values, dict) or any(
        not label or not _is_valid_percent(percent) for label, percent in values.items()
    ):
        raise ThresholdConfigurationError(
            f"{THRESHOLDS_FILENAME} must map labels to whole percentages in 5% increments."
        )
    return values


def read_overrides() -> dict[str, float]:
    """Read a fresh snapshot of saved overrides for the next inference."""
    path = Path(settings.STATE_DIR) / THRESHOLDS_FILENAME
    try:
        path.stat()
        with _lock(path):
            return {label: percent / 100 for label, percent in _load_percentages(path).items()}
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ThresholdConfigurationError(f"Could not read {THRESHOLDS_FILENAME}.") from exc


def get_thresholds() -> dict[str, float]:
    """Return checkpoint defaults with operator overrides for known labels."""
    defaults = _checkpoint_thresholds()
    overrides = read_overrides()
    return {label: overrides.get(label, value) for label, value in defaults.items()}


def _write_percentages(path, values):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.stem}-",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(values, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            with suppress(FileNotFoundError):
                temporary.unlink()


def set_threshold(label: str, percent: int) -> dict[str, float]:
    """Save one threshold atomically and return the effective settings."""
    if not _is_valid_percent(percent):
        raise ValueError("Choose a whole percentage from 0 to 100 in 5% increments.")
    defaults = _checkpoint_thresholds()
    if not isinstance(label, str) or label not in defaults:
        raise ValueError("Choose a SecBERT attack label from this checkpoint.")
    path = Path(settings.STATE_DIR) / THRESHOLDS_FILENAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock(path):
            values = _load_percentages(path)
            values[label] = percent
            _write_percentages(path, values)
    except OSError as exc:
        raise ThresholdConfigurationError(f"Could not save {THRESHOLDS_FILENAME}.") from exc
    return {name: values[name] / 100 if name in values else value for name, value in defaults.items()}
